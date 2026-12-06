# Benchmarks

Throughput of `mjrender.engine` on a single **NVIDIA L4** GPU at **`128×128`** resolution,
measured in **Steps Per Second (SPS)** with **`mujoco_warp` physics (`mjw.step`) included**
(`n_substeps=1`: 1 physics step + 1 zero-copy `128×128` RGB frame per world per iteration).

## Setup

- **GPU:** 1× NVIDIA L4 (24 GB VRAM, Ada Lovelace `sm_89`), GCP `g2-standard-8`, Ubuntu 24.04 LTS
- **Driver / CUDA:** NVIDIA Open Driver `595.112.07`, CUDA Driver `13.2` / Warp Toolkit `13.4`
- **Versions:** `mujoco==4.1.0`, `mujoco-warp==4.1.0`, `warp-lang==1.20.0`, `warp-optix==0.3.2`,
  `pyoptix==9.1.2`
- **Scene:** Canonical Franka FR3 tabletop scene ([`src/mjrender/scene.py`](src/mjrender/scene.py))
  with 7-DOF articulated arm, 3-light studio rig, checkerboard floor, and `dt = 0.002 s`
- **Measurement:** Zero-copy GPU-resident outputs via `mjrender.step_and_render(renderer, n_substeps=1)`
  with CUDA-graph `mjw.step` (and fused `step + render` CUDA graph on `warp`). 20 warmup steps
  excluded; 200 measured steps (`100` at `nworld=2048`), bracketed by `wp.synchronize_device`.
  Every cell verified active physics motion (`qpos` advancing) and non-zero RGB output.
  *(Per [THIRD_PARTY.md](THIRD_PARTY.md), NVIDIA `ovrtx` benchmark numbers are omitted.)*

---

## 1. Mesh Scene (`128×128`, SPS)

Canonical FR3 visual scene: **34 rendered geoms** (`30` triangle meshes + `1` plane, `1` box,
`1` cylinder, `1` sphere).

| `nworld` | Physics Only (`mjw.step`) | `warp` (shadows on) | `warp` (shadows off) | `warp-optix` (shadows on) | `warp-optix` (shadows off) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,157.3 | 1,246.5 | 1,995.4 | 2,711.9 | 2,753.5 |
| 16 | 64,612.1 | 10,294.6 | 19,494.8 | 40,084.1 | 43,162.8 |
| 64 | 248,975.0 | 15,331.3 | 33,393.7 | 83,937.0 | 110,305.7 |
| 128 | 485,799.3 | 16,756.4 | 38,053.1 | 96,456.8 | 131,345.0 |
| 256 | 953,277.3 | 17,530.0 | 40,832.6 | 100,627.5 | 138,410.7 |
| 512 | 1,868,788.6 | 17,888.5 | 42,063.6 | 104,792.5 | 147,361.4 |
| 1024 | 3,478,711.2 | 18,113.5 | 42,802.0 | **105,713.7** | **149,687.0** |
| 2048 | 5,996,453.5 | **18,244.0** | **43,043.2** | 104,791.3 | 149,158.1 |

---

## 2. Primitive Shapes Scene (`128×128`, SPS)

Identical FR3 physics, lighting, materials, and camera, with all 30 rendered meshes replaced by
bounding-box analytic primitives: **34 rendered geoms** (`0` rendered meshes — `30` boxes,
`2` cylinders, `1` sphere, `1` plane).

| `nworld` | Physics Only (`mjw.step`) | `warp` (shadows on) | `warp` (shadows off) | `warp-optix` (shadows on) | `warp-optix` (shadows off) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,162.6 | 3,198.2 | 3,554.6 | 2,674.9 | 2,650.5 |
| 16 | 64,313.8 | 31,691.4 | 39,206.8 | 39,361.4 | 40,924.4 |
| 64 | 248,703.7 | 57,031.1 | 81,479.4 | 76,230.0 | 102,225.4 |
| 128 | 487,132.9 | 63,448.7 | 96,332.4 | 85,516.4 | 124,056.1 |
| 256 | 957,236.8 | 65,869.3 | 102,206.9 | 86,931.8 | 131,055.3 |
| 512 | 1,866,686.0 | 65,398.2 | 101,092.5 | 91,866.6 | 137,951.3 |
| 1024 | 3,456,762.4 | 64,862.0 | 101,656.8 | 91,897.9 | 142,234.9 |
| 2048 | 5,982,344.3 | **65,918.3** | **103,642.9** | **92,762.6** | **145,279.7** |

---

## Notes

- **Meshes vs. primitives on software `warp`:** Replacing triangle meshes with analytic primitives
  speeds up `warp` by **3.6×** with shadows on (`18.2k → 65.9k SPS`) and **2.4×** with shadows off
  (`43.0k → 103.6k SPS`), since software ray-box/cylinder/sphere intersection avoids per-mesh BVH
  traversal.
- **Hardware RT cores on `warp-optix`:** OptiX intersects triangle meshes directly in fixed-function
  RT hardware, reaching **105.7k SPS** (shadows on) / **149.7k SPS** (shadows off) on meshes —
  **5.8× faster than `warp` on meshes** and **1.4× faster on primitives** at `nworld >= 64`.
- **Single-world latency (`nworld=1`):** On primitives at `nworld=1`, `warp` (`3,198 SPS`) edges out
  `warp-optix` (`2,675 SPS`) because `warp` captures `mjw.step + render` into a single fused CUDA
  graph, whereas `warp-optix==0.3.2` executes OptiX BVH refit and launch outside CUDA graph capture
  (while still using a CUDA graph for `mjw.step`).
- **Batch saturation:** On 1× L4 at `128×128`, rendering saturates GPU throughput around
  `nworld=256–1024`; physics alone continues scaling to **~6.0M SPS** at `nworld=2048`.
- **Zero-copy DLPack:** Outputs stay on GPU (`(nworld*ncam, 128, 128, 3)` `uint8`, optional
  zero-copy `(nworld, 128, 128)` `float32` depth view) and export via `mjrender.to_dlpack(...)`
  without PCIe readback.
