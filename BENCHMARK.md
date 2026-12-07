# Benchmarks

Throughput of `mjrender.engine` at **`128×128`** resolution, measured in **Steps Per Second
(SPS)** with **`mujoco_warp` physics (`mjw.step`) included** (`n_substeps=1`: 1 physics step +
1 zero-copy `128×128` RGB frame per world per iteration).

## Setup

- **GPUs:**
  - **1× NVIDIA L4** (24 GB VRAM, Ada Lovelace `sm_89`), GCP `g2-standard-8` (`g2-standard-4` for `ovrtx`)
  - **1× NVIDIA RTX PRO 6000 Blackwell Server Edition** (96 GB VRAM, Blackwell `sm_120`), GCP `g4-standard-48`
- **OS / Driver / CUDA:** Ubuntu 24.04 LTS, NVIDIA Open Driver `595.112.07`, CUDA Driver `13.2` / Warp Toolkit `13.4`
- **Versions:** `mujoco==4.1.0`, `mujoco-warp==4.1.0`, `warp-lang==1.20.0`, `warp-optix==0.3.2`,
  `pyoptix==9.1.2`, `ovrtx==0.7.0.1794596436`, `ovstage==0.4.0.1794520352`
- **Scene:** Canonical Franka FR3 tabletop scene ([`src/mjrender/scene.py`](src/mjrender/scene.py))
  with 7-DOF articulated arm, 3-light studio rig, checkerboard floor, and `dt = 0.002 s`
- **Measurement:** Zero-copy GPU-resident outputs via `mjrender.step_and_render(renderer, n_substeps=1)`
  with CUDA-graph `mjw.step` (and fused `step + render` CUDA graph on `warp`). `ovrtx` runs in
  `MinimalRendering` mode (direct-light RTX raytracing via `PointInstancer` + batched GPU Fabric
  pose updates + tiled `MultiEnv` `RenderProduct` + zero-copy CUDA DLPack untiling). Every cell
  verified active physics motion (`qpos` advancing) and non-zero RGB output.
  *(Review [THIRD_PARTY.md](THIRD_PARTY.md) regarding NVIDIA `ovrtx` license terms before
  republishing `ovrtx` performance results.)*

---

## NVIDIA RTX PRO 6000 Blackwell (96 GB)

### 1. Mesh Scene (`128×128`, SPS)

Canonical FR3 visual scene: **34 rendered geoms** (`30` triangle meshes + `1` plane, `1` box,
`1` cylinder, `1` sphere).

| `nworld` | Physics Only (`mjw.step`) | `warp` (shadows on) | `warp` (shadows off) | `warp-optix` (shadows on) | `warp-optix` (shadows off) | `ovrtx` (shadows on) | `ovrtx` (shadows off) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,485.4 | 1,359.7 | 1,957.0 | 3,391.3 | 3,513.8 | 600.3 | 567.4 |
| 16 | 69,821.6 | 18,063.9 | 26,990.6 | 50,526.7 | 52,384.8 | 8,022.7 | 7,765.4 |
| 64 | 269,791.5 | 42,306.3 | 74,538.2 | 160,892.8 | 178,044.9 | 23,116.2 | 23,711.9 |
| 128 | 528,634.3 | 54,858.9 | 105,732.3 | 255,685.1 | 291,420.1 | 35,320.7 | 36,161.8 |
| 256 | 1,041,686.9 | 64,466.6 | 133,899.4 | 365,767.0 | 442,395.7 | 52,791.6 | 54,531.6 |
| 512 | 2,039,867.1 | 70,810.4 | 154,508.2 | 469,254.0 | 600,470.3 | 56,580.2 | 58,278.3 |
| 1024 | 4,053,571.4 | 73,976.0 | 166,181.7 | 544,381.8 | 707,961.6 | 77,091.3 | 76,286.5 |
| 2048 | 8,023,733.3 | 76,157.2 | 173,547.9 | 597,066.9 | 812,284.5 | 102,321.5 | 101,537.7 |
| 4096 | 14,555,277.3 | 77,355.6 | 179,008.8 | 621,315.9 | 884,383.6 | 130,550.3 | 127,389.2 |
| 8192 | 24,234,111.0 | **78,286.8** | **185,245.6** | **644,531.8** | **906,812.5** | **152,856.0** | **155,864.2** |

### 2. Primitive Shapes Scene (`128×128`, SPS)

Identical FR3 physics, lighting, materials, and camera, with all 30 rendered meshes replaced by
bounding-box analytic primitives: **34 rendered geoms** (`0` rendered meshes — `30` boxes,
`2` cylinders, `1` sphere, `1` plane).

| `nworld` | Physics Only (`mjw.step`) | `warp` (shadows on) | `warp` (shadows off) | `warp-optix` (shadows on) | `warp-optix` (shadows off) | `ovrtx` (shadows on) | `ovrtx` (shadows off) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,481.7 | 3,589.1 | 3,824.3 | 3,499.8 | 3,619.2 | 572.4 | 593.0 |
| 16 | 69,411.2 | 48,261.8 | 53,335.7 | 50,017.4 | 52,885.5 | 7,788.0 | 7,877.7 |
| 64 | 270,068.3 | 131,622.8 | 160,154.1 | 159,422.7 | 178,593.6 | 23,765.7 | 23,750.7 |
| 128 | 526,881.4 | 186,070.7 | 242,940.7 | 247,550.9 | 290,198.2 | 36,520.8 | 36,437.9 |
| 256 | 1,040,658.0 | 236,122.8 | 332,172.9 | 349,440.8 | 433,273.4 | 55,782.5 | 56,575.0 |
| 512 | 2,043,585.0 | 272,984.7 | 405,000.2 | 446,810.8 | 589,684.4 | 60,053.0 | 60,373.3 |
| 1024 | 4,044,573.3 | 293,437.0 | 451,906.6 | 511,522.5 | 699,062.7 | 78,161.2 | 79,915.9 |
| 2048 | 7,975,407.4 | 312,934.5 | 487,289.0 | 554,710.3 | 787,962.4 | 102,039.4 | 114,883.9 |
| 4096 | 14,565,743.1 | 324,828.7 | 506,898.6 | **593,299.5** | 864,998.0 | 127,741.2 | 129,449.9 |
| 8192 | 24,216,860.1 | **327,209.8** | **512,039.2** | 584,346.2 | **876,995.1** | **156,706.6** | **163,499.2** |

---

## NVIDIA L4 (24 GB)

### 1. Mesh Scene (`128×128`, SPS)

| `nworld` | Physics Only (`mjw.step`) | `warp` (shadows on) | `warp` (shadows off) | `warp-optix` (shadows on) | `warp-optix` (shadows off) | `ovrtx` (shadows on) | `ovrtx` (shadows off) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,157.3 | 1,246.5 | 1,995.4 | 2,711.9 | 2,753.5 | 174.9 | 188.7 |
| 16 | 64,612.1 | 10,294.6 | 19,494.8 | 40,084.1 | 43,162.8 | 2,360.3 | 2,276.9 |
| 64 | 248,975.0 | 15,331.3 | 33,393.7 | 83,937.0 | 110,305.7 | 8,012.3 | 9,639.3 |
| 128 | 485,799.3 | 16,756.4 | 38,053.1 | 96,456.8 | 131,345.0 | 9,808.2 | 9,957.6 |
| 256 | 953,277.3 | 17,530.0 | 40,832.6 | 100,627.5 | 138,410.7 | 13,179.9 | 13,260.6 |
| 512 | 1,868,788.6 | 17,888.5 | 42,063.6 | 104,792.5 | 147,361.4 | 16,411.5 | 17,604.4 |
| 1024 | 3,478,711.2 | 18,113.5 | 42,802.0 | **105,713.7** | **149,687.0** | 19,848.5 | 19,500.6 |
| 2048 | 5,996,453.5 | **18,244.0** | **43,043.2** | 104,791.3 | 149,158.1 | **22,338.5** | **23,280.5** |

### 2. Primitive Shapes Scene (`128×128`, SPS)

| `nworld` | Physics Only (`mjw.step`) | `warp` (shadows on) | `warp` (shadows off) | `warp-optix` (shadows on) | `warp-optix` (shadows off) | `ovrtx` (shadows on) | `ovrtx` (shadows off) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,162.6 | 3,198.2 | 3,554.6 | 2,674.9 | 2,650.5 | 218.8 | 215.6 |
| 16 | 64,313.8 | 31,691.4 | 39,206.8 | 39,361.4 | 40,924.4 | 2,875.6 | 2,682.0 |
| 64 | 248,703.7 | 57,031.1 | 81,479.4 | 76,230.0 | 102,225.4 | 9,209.5 | 9,641.5 |
| 128 | 487,132.9 | 63,448.7 | 96,332.4 | 85,516.4 | 124,056.1 | 11,083.5 | 11,480.1 |
| 256 | 957,236.8 | 65,869.3 | 102,206.9 | 86,931.8 | 131,055.3 | 13,917.9 | 13,856.0 |
| 512 | 1,866,686.0 | 65,398.2 | 101,092.5 | 91,866.6 | 137,951.3 | 18,110.5 | 18,282.2 |
| 1024 | 3,456,762.4 | 64,862.0 | 101,656.8 | 91,897.9 | 142,234.9 | 20,080.7 | 20,355.1 |
| 2048 | 5,982,344.3 | **65,918.3** | **103,642.9** | **92,762.6** | **145,279.7** | **23,534.8** | **24,025.2** |

---

## Notes

- **RTX PRO 6000 Blackwell vs. L4:** Blackwell delivers **6.1×** higher peak `warp-optix` throughput
  on meshes (**906.8k** vs. **149.7k SPS** shadows off; **644.5k** vs. **105.7k SPS** shadows on),
  **4.3–5.0×** higher `warp` throughput, and **6.8×** higher `ovrtx` throughput (**155.9k** vs.
  **23.3k SPS** on meshes; **163.5k** vs. **24.0k SPS** on primitives), while scaling cleanly to
  `nworld=8192` in 96 GB VRAM (and **24.2M SPS** physics-only).
- **Hardware RT cores (`warp-optix` & `ovrtx`) vs. software `warp` on meshes:**
  - `warp-optix` hits **644.5k SPS** (shadows on) / **906.8k SPS** (shadows off) on RTX PRO 6000 —
    **8.2×** faster than software `warp` with shadows on (`78.3k SPS`).
  - `ovrtx` (`MinimalRendering`, `PointInstancer` + batched GPU Fabric writes) surpasses software
    `warp` with shadows on at high batch sizes on both GPUs (**152.9k vs. 78.3k SPS** on RTX PRO
    6000; **22.3k vs. 18.2k SPS** on L4), and scales nearly linearly with `nworld` because a single
    `DynamicInstancer` prim eliminates per-prim USD/Hydra sync overhead.
- **Meshes vs. primitives:** Replacing triangle meshes with bounding-box primitives boosts software
  `warp` by **4.2×** on RTX PRO 6000 (`78.3k → 327.2k SPS` shadows on) and **3.6×** on L4
  (`18.2k → 65.9k SPS`), whereas hardware RT backends (`warp-optix` and `ovrtx`) run at nearly
  identical speed on meshes and primitives.
- **Zero-copy DLPack:** All three backends (`warp`, `warp-optix`, `ovrtx`) keep rendered RGB on GPU
  as `(nworld*ncam, H, W, 3)` `uint8` arrays exported via `mjrender.to_dlpack(...)` without host
  readback.
