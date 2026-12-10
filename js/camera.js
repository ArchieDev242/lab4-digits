// Camera / photo -> center square -> 28x28 -> classify()

const INPUT_SIZE = 28;
const PIXEL_COUNT = INPUT_SIZE * INPUT_SIZE;
const MIN_CONFIDENCE = 0.6;
const LOOP_DELAY_MS = 150;

// frame processing
const WORK_SIZE = 112;       // working resolution
const DIGIT_BOX = 20;        // MNIST digit fills ~20x20 of 28x28
const NOISE_CUT = 0.2;       // below = paper
const INK_THRESHOLD = 0.35;  // above = ink
const MIN_INK_PIXELS = 15;
const STROKE_RATIO = 0.04;   // stroke width / digit size

const video = document.getElementById('video');
const photo = document.getElementById('photo');
const roi = document.getElementById('roi');
const roi_size = document.getElementById('roi_size');
const input_canvas = document.getElementById('input_canvas');
const input_ctx = input_canvas.getContext('2d', { willReadFrequently: true });
const preprocess_toggle = document.getElementById('preprocess_toggle');
const placeholder = document.getElementById('placeholder');
const cam_btn = document.getElementById('cam_btn');
const stop_btn = document.getElementById('stop_btn');

const work_canvas = document.createElement('canvas');
work_canvas.width = WORK_SIZE;
work_canvas.height = WORK_SIZE;
const work_ctx = work_canvas.getContext('2d', { willReadFrequently: true });

let source = null; // video or photo

const set_status = (text, is_error = false) => {
  const status_el = document.getElementById('status');
  status_el.textContent = text;
  status_el.classList.toggle('is-error', is_error);
};

// show one source (video / photo / null) and hide the rest
const show_source = (el) => {
  source = el;
  video.classList.toggle('hidden', el !== video);
  photo.classList.toggle('hidden', el !== photo);
  placeholder.classList.toggle('hidden', el !== null);
  roi.classList.toggle('hidden', el === null);
  cam_btn.disabled = el === video;
  stop_btn.disabled = el !== video;
};

const get_source_size = () => {
  if(source === video) return [video.videoWidth, video.videoHeight];
  return [photo.naturalWidth, photo.naturalHeight];
};

// center square, side = roi_size% of short side
const get_crop_box = () => {
  const [width, height] = get_source_size();
  const side = Math.min(width, height) * roi_size.value / 100;
  return { x: (width - side) / 2, y: (height - side) / 2, side };
};

const draw_roi = () => {
  if(!source) return;

  const [width] = get_source_size();
  if(!width) return;

  const scale = source.clientWidth / width;
  const box = get_crop_box();

  roi.style.left = `${box.x * scale}px`;
  roi.style.top = `${box.y * scale}px`;
  roi.style.width = `${box.side * scale}px`;
  roi.style.height = `${box.side * scale}px`;
};

// ---------- frame processing ----------

const get_percentile = (values, p) => {
  const sorted = Float32Array.from(values).sort();
  return sorted[Math.floor((sorted.length - 1) * p)];
};

// RGBA -> ink map 0..1 (1 = stroke)
const get_ink_map = (pixels) => {
  const count = WORK_SIZE * WORK_SIZE;
  const gray = new Float32Array(count);

  for(let i = 0; i < count; i++)
  {
    gray[i] = 0.299 * pixels[i * 4] + 0.587 * pixels[i * 4 + 1] + 0.114 * pixels[i * 4 + 2];
  }

  // dark background -> invert so stroke is dark
  if(get_percentile(gray, 0.5) < 128)
  {
    for(let i = 0; i < count; i++) gray[i] = 255 - gray[i];
  }

  const paper = get_percentile(gray, 0.9);
  const dark = get_percentile(gray, 0.01);
  const range = Math.max(paper - dark, 40);
  const ink = new Float32Array(count);

  for(let i = 0; i < count; i++)
  {
    const value = (paper - gray[i]) / range;
    ink[i] = value < NOISE_CUT ? 0 : Math.min(value, 1);
  }

  return ink;
};

// drop blobs touching frame edge (table, paper edge, shadow)
const remove_border_blobs = (ink) => {
  const count = WORK_SIZE * WORK_SIZE;
  const labels = new Int32Array(count).fill(-1);
  const blobs = [];

  for(let start = 0; start < count; start++)
  {
    if(labels[start] !== -1 || ink[start] < INK_THRESHOLD) continue;

    const blob = { pixels: [], touches_border: false };
    const stack = [start];
    labels[start] = blobs.length;

    while(stack.length)
    {
      const idx = stack.pop();
      const x = idx % WORK_SIZE;
      const y = Math.floor(idx / WORK_SIZE);
      blob.pixels.push(idx);

      if(x === 0 || y === 0 || x === WORK_SIZE - 1 || y === WORK_SIZE - 1) blob.touches_border = true;

      const neighbours = [idx - 1, idx + 1, idx - WORK_SIZE, idx + WORK_SIZE];
      for(const next of neighbours)
      {
        if(next < 0 || next >= count) continue;
        if(Math.abs((next % WORK_SIZE) - x) > 1) continue;
        if(labels[next] !== -1 || ink[next] < INK_THRESHOLD) continue;
        labels[next] = blobs.length;
        stack.push(next);
      }
    }

    blobs.push(blob);
  }

  const inner = blobs.filter((blob) => !blob.touches_border);
  const biggest = Math.max(0, ...inner.map((blob) => blob.pixels.length));
  const keep = new Uint8Array(count);

  for(const blob of inner)
  {
    if(blob.pixels.length < biggest * 0.1) continue;
    for(const idx of blob.pixels) keep[idx] = 1;
  }

  const result = new Float32Array(count);
  for(let i = 0; i < count; i++)
  {
    // keep faint pixels too (anti-aliasing)
    if(keep[i] || (ink[i] > 0 && ink[i] < INK_THRESHOLD)) result[i] = ink[i];
  }

  return result;
};

const get_bbox = (ink) => {
  let min_x = WORK_SIZE;
  let min_y = WORK_SIZE;
  let max_x = -1;
  let max_y = -1;
  let ink_count = 0;

  for(let i = 0; i < ink.length; i++)
  {
    if(ink[i] < INK_THRESHOLD) continue;
    const x = i % WORK_SIZE;
    const y = Math.floor(i / WORK_SIZE);
    min_x = Math.min(min_x, x);
    min_y = Math.min(min_y, y);
    max_x = Math.max(max_x, x);
    max_y = Math.max(max_y, y);
    ink_count++;
  }

  if(ink_count < MIN_INK_PIXELS) return null;
  return { x: min_x, y: min_y, w: max_x - min_x + 1, h: max_y - min_y + 1 };
};

// thicken stroke: max filter (x, then y)
const thicken = (ink, radius) => {
  const tmp = new Float32Array(ink.length);
  const out = new Float32Array(ink.length);

  for(let y = 0; y < WORK_SIZE; y++)
  {
    for(let x = 0; x < WORK_SIZE; x++)
    {
      let max_value = 0;
      for(let d = -radius; d <= radius; d++)
      {
        const nx = x + d;
        if(nx >= 0 && nx < WORK_SIZE) max_value = Math.max(max_value, ink[y * WORK_SIZE + nx]);
      }
      tmp[y * WORK_SIZE + x] = max_value;
    }
  }

  for(let y = 0; y < WORK_SIZE; y++)
  {
    for(let x = 0; x < WORK_SIZE; x++)
    {
      let max_value = 0;
      for(let d = -radius; d <= radius; d++)
      {
        const ny = y + d;
        if(ny >= 0 && ny < WORK_SIZE) max_value = Math.max(max_value, tmp[ny * WORK_SIZE + x]);
      }
      out[y * WORK_SIZE + x] = max_value;
    }
  }

  return out;
};

// white digit on black, ~20x20 centered in 28x28 (MNIST style)
const draw_mnist_style = (ink) => {
  const first_box = get_bbox(ink);
  if(!first_box) return false;

  const radius = Math.max(1, Math.round(Math.max(first_box.w, first_box.h) * STROKE_RATIO));
  const thick = thicken(ink, radius);
  const box = get_bbox(thick);
  if(!box) return false;

  const image = work_ctx.createImageData(WORK_SIZE, WORK_SIZE);
  for(let i = 0; i < thick.length; i++)
  {
    const value = Math.round(thick[i] * 255);
    image.data[i * 4] = value;
    image.data[i * 4 + 1] = value;
    image.data[i * 4 + 2] = value;
    image.data[i * 4 + 3] = 255;
  }
  work_ctx.putImageData(image, 0, 0);

  const scale = DIGIT_BOX / Math.max(box.w, box.h);
  const draw_w = box.w * scale;
  const draw_h = box.h * scale;

  input_ctx.fillStyle = '#000';
  input_ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  input_ctx.imageSmoothingQuality = 'high';
  input_ctx.drawImage(
    work_canvas,
    box.x, box.y, box.w, box.h,
    (INPUT_SIZE - draw_w) / 2, (INPUT_SIZE - draw_h) / 2, draw_w, draw_h
  );

  return true;
};

// ---------- model features ----------

// 28x28 pixels -> 0xRRGGBB for Edge Impulse
const read_input_features = () => {
  const pixels = input_ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
  const features = new Array(PIXEL_COUNT);

  for(let i = 0; i < PIXEL_COUNT; i++)
  {
    const r = pixels[i * 4];
    const g = pixels[i * 4 + 1];
    const b = pixels[i * 4 + 2];
    features[i] = (r << 16) | (g << 8) | b;
  }

  return features;
};

// null if no digit found
const get_features = () => {
  const box = get_crop_box();

  if(!preprocess_toggle.checked)
  {
    input_ctx.drawImage(source, box.x, box.y, box.side, box.side, 0, 0, INPUT_SIZE, INPUT_SIZE);
    return read_input_features();
  }

  work_ctx.imageSmoothingQuality = 'high';
  work_ctx.drawImage(source, box.x, box.y, box.side, box.side, 0, 0, WORK_SIZE, WORK_SIZE);

  const pixels = work_ctx.getImageData(0, 0, WORK_SIZE, WORK_SIZE).data;
  const ink = remove_border_blobs(get_ink_map(pixels));
  if(!draw_mnist_style(ink)) return null;

  return read_input_features();
};

const render_empty = () => {
  input_ctx.fillStyle = '#000';
  input_ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  document.getElementById('top_label').textContent = '–';
  document.getElementById('confidence').textContent = 'цифру не знайдено';
  document.getElementById('bars').innerHTML = '';
};

const render_results = (results, infer_ms) => {
  const sorted = [...results].sort((a, b) => b.value - a.value);
  const best = sorted[0];

  document.getElementById('top_label').textContent = best.value >= MIN_CONFIDENCE ? best.label : '?';
  document.getElementById('confidence').textContent = `${best.label}: ${(best.value * 100).toFixed(1)}%`;
  document.getElementById('infer_time').textContent = `Інференс у WASM: ${infer_ms.toFixed(1)} мс`;

  const by_label = [...results].sort((a, b) => a.label.localeCompare(b.label));
  document.getElementById('bars').innerHTML = by_label
    .map((item) => `
      <div class = "bar ${item.label === best.label ? 'is-top' : ''}">
        <span class = "bar-label">${item.label}</span>
        <div class = "bar-track">
          <div class = "bar-fill" style = "width: ${(item.value * 100).toFixed(1)}%"></div>
        </div>
        <span class = "bar-value">${item.value.toFixed(2)}</span>
      </div>`)
    .join('');
};

const run_once = () => {
  if(!is_model_ready || !source) return;

  const features = get_features();
  if(!features)
  {
    render_empty();
    return;
  }

  const start_time = performance.now();
  const results = classify(features);
  const infer_ms = performance.now() - start_time;

  render_results(results, infer_ms);
};

const camera_loop = () => {
  if(source !== video) return;
  run_once();
  setTimeout(camera_loop, LOOP_DELAY_MS);
};

const stop_camera = () => {
  if(!video.srcObject) return;
  video.srcObject.getTracks().forEach((track) => track.stop());
  video.srcObject = null;
};

const handle_camera_click = async () => {
  try
  {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
    video.srcObject = stream;
    show_source(video);
    video.onloadedmetadata = () => { draw_roi(); camera_loop(); };
  } catch(err)
  {
    set_status(`Камера недоступна (${err.name}). Вибери файл з картинкою.`, true);
  }
};

const handle_file_change = (e) => {
  const file = e.target.files[0];
  if(!file) return;

  stop_camera();
  photo.onload = () => { draw_roi(); run_once(); };
  photo.src = URL.createObjectURL(file);
  show_source(photo);
  e.target.value = '';
};

const handle_stop_click = () => {
  stop_camera();
  show_source(null);
  render_empty();
  document.getElementById('confidence').innerHTML = '&nbsp;';
  document.getElementById('infer_time').textContent = '';
};

const handle_roi_size_change = () => {
  document.getElementById('roi_size_value').textContent = `${roi_size.value}%`;
  draw_roi();
  if(source === photo) run_once();
};

cam_btn.addEventListener('click', handle_camera_click);
stop_btn.addEventListener('click', handle_stop_click);
document.getElementById('file_input').addEventListener('change', handle_file_change);
roi_size.addEventListener('input', handle_roi_size_change);
preprocess_toggle.addEventListener('change', () => { if(source === photo) run_once(); });
window.addEventListener('resize', draw_roi);