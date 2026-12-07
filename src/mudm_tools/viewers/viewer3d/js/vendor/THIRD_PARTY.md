# Third-party components vendored for the 3D viewer

| Component | Version | Licence | Source / notice |
| --- | --- | --- | --- |
| three.js (with the examples used: OrbitControls, GLTFLoader, DRACOLoader, BufferGeometryUtils) | r171 | MIT | `three/LICENSE` |
| Draco decoder (`draco/draco_decoder.wasm`, `draco/draco_wasm_wrapper.js`) | see `MANIFEST.json` | Apache-2.0 | https://github.com/google/draco |
| meshoptimizer decoder (`three/examples/jsm/libs/meshopt_decoder.module.js`) | bundled with three.js r171 | MIT | licence header in the file |
| hyparquet (`hyparquet.min.js`) | 1.26.1 | MIT | https://github.com/hyparam/hyparquet |
| fzstd (`fzstd.mjs`) | 0.1.1 | MIT | `fzstd.LICENSE` |

`scripts/vendor_viewer3d_libs.py` re-vendors three.js and Draco and rewrites `MANIFEST.json` (SHA-256 per file).
