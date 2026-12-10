// Edge Impulse WASM model wrapper.
// Module must be a global var defined before edge-impulse-standalone.js,
// or Emscripten won't call onRuntimeInitialized.

let is_model_ready = false;

var Module = {
  onRuntimeInitialized: () => {
    Module.init();
    is_model_ready = true;
    show_model_info();
  }
};

const show_model_info = () => {
  const status_el = document.getElementById('status');
  status_el.classList.add('is-ready');
  const project = Module.get_project ? Module.get_project() : null;

  if(project)
  {
    status_el.textContent = `Модель готова: ${project.owner} / ${project.name} (deploy v${project.deploy_version}). Вибери камеру або файл.`;
  } else
  {
    status_el.textContent = 'Модель готова. Вибери камеру або файл.';
  }
};

// Same as Edge Impulse run-impulse.js: copy to WASM heap, classify, free.
const classify = (features) => {
  const float_arr = new Float32Array(features);
  const n_bytes = float_arr.length * float_arr.BYTES_PER_ELEMENT;
  const ptr = Module._malloc(n_bytes);
  const heap = new Uint8Array(Module.HEAPU8.buffer, ptr, n_bytes);
  heap.set(new Uint8Array(float_arr.buffer));

  const ret = Module.run_classifier(heap.byteOffset, features.length, false);
  Module._free(ptr);

  if(ret.result !== 0)
  {
    throw new Error(`Classification failed: ${ret.result}`);
  }

  const results = [];
  for(let i = 0; i < ret.size(); i++)
  {
    const item = ret.get(i);
    results.push({ label: item.label, value: item.value });
    item.delete();
  }
  ret.delete();

  return results;
};
