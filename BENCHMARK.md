# Benchmarks & Optimization Notes

Performance evaluation of `mjrender` on a single **NVIDIA L4** GPU, focused on maximizing
**Steps Per Second (SPS) with `mujoco_warp` physics (`mjw.step`) included** so every
rendered observation reflects live environment state changes.

## Headline Results (1× NVIDIA L4, FR3 Tabletop Scene)

| Workload | Baseline | Optimized | Speedup |
| --- | ---: | ---: | ---: |
| `warp-optix` `128×128`, `nw=1`, 1 substep (shadows on) | 76.9 SPS | **2,845.1 SPS** | **37.0×** |
| `warp-optix` `128×128`, `nw=16`, 1 substep (shadows on) | 1,237.2 SPS | **39,818.5 SPS** | **32.2×** |
| `warp-optix` `128×128`, `nw=256`, 1 substep (shadows on) | 16,052.0 SPS | **99,240.0 SPS** | **6.2×** |
| `warp-optix` `128×128`, `nw=1024`, 1 substep (shadows on) | — | **106,084.1 SPS** | — |
| `warp-optix` `128×128`, `nw=256`, 1 substep (shadows off) | — | **134,377.7 SPS** | — |
| `warp-optix` `128×128`, `nw=1024`, 4 substeps/frame (shadows off) | — | **533,666.7 sim SPS** *(133,416.7 FPS)* | — |
| `warp` `128×128`, `nw=1`, 1 substep (shadows on) | 75.9 SPS | **1,242.0 SPS** | **16.4×** |
| `warp` `128×128`, `nw=256`, 1 substep (shadows on) | 9,016.9 SPS | **17,562.7 SPS** | **1.95×** |
| `warp` `128×128`, `nw=1024`, 4 substeps/frame (shadows off) | — | **163,696.8 sim SPS** *(40,924.2 FPS)* | — |
| `mitsuba` `1280×720`, 16 spp + OptiX denoiser | 4.87 FPS | **9.25 FPS** | **1.90×** |
| `mitsuba` `256×256`, 8 spp + OptiX denoiser | 6.06 FPS | **14.60 FPS** | **2.41×** |
| `mitsuba` `128×128`, 8 spp + OptiX denoiser | 6.17 FPS | **14.60 FPS** | **2.37×** |

---

## Hardware, Software, and Methodology

- **GPU:** 1× NVIDIA L4 (24 GB VRAM, Ada Lovelace `sm_89`, 22 GiB usable in Warp)
- **Host:** GCP `g2-standard-8` (8 vCPU, 32 GB RAM, Ubuntu 24.04 LTS)
- **Driver / CUDA:** NVIDIA Open Driver `595.112.07`, CUDA Driver `13.2` / Warp Toolkit `13.4`
- **Pinned versions:** `mujoco==4.1.0`, `mujoco-warp==4.1.0`, `warp-lang==1.20.0`,
  `warp-optix==0.3.2`, `pyoptix==9.1.2`, `mitsuba==3.9.1`
- **Scene:** Canonical Franka FR3 tabletop scene ([`src/mjrender/scene.py`](src/mjrender/scene.py))
  — 38 geometries, articulated FR3 + props, 3-light studio rig, checkerboard floor, `dt = 0.002 s`
- **Baseline reference:** Commit `e57cdf4` (eager `mjw.step` + `mjw.refit_bvh` + `mjw.render` +
  `packed_rgb` + per-step pinned PCIe `read_rgb` host sync).
- **Measurement contract:**
  - Kernel compilation, scene setup, and warmup iterations (20 steps for Warp/OptiX; 2–3 frames
    for Mitsuba) are excluded from the timed window.
  - Timed windows are bracketed with `wp.synchronize_device("cuda:0")` (200 iterations for
    `128×128` and `256×256`; 100 iterations for `640×480` and `1280×720`).
  - Every benchmark run verifies that physics state actually advanced (`qpos` changed) and that
    rendered RGB pixels are non-zero.
  - **Definitions:** `sim_sps = (iterations * nworld * n_substeps) / elapsed_s` and
    `render_fps = (iterations * nworld) / elapsed_s` (equal when `n_substeps == 1`).
  - **NVIDIA `ovrtx` note:** Per [THIRD_PARTY.md](THIRD_PARTY.md), `ovrtx` throughput numbers
    are omitted from this public report; users can benchmark it privately via
    `uv run mjrender benchmark --backend ovrtx --host render-host`.

---

## 1. Physics-Only Ceiling (`mjw.step`)

Before touching rendering, profiling `mjw.step` alone on L4 revealed the single largest
bottleneck in naive `mujoco_warp` loops: **~12 ms/step of Python-side kernel launch overhead**
when `mjw.step` runs eagerly. Capturing `mjw.step` into a CUDA graph removes nearly all CPU
launch overhead (~50× speedup across every batch size):

| `nworld` | Eager `mjw.step` | CUDA Graph `mjw.step` | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 82.3 SPS *(12.15 ms)* | **4,155.7 SPS** *(0.241 ms)* | 50.5× |
| 16 | 1,310.3 SPS *(12.21 ms)* | **64,568.6 SPS** *(0.248 ms)* | 49.3× |
| 64 | 5,141.5 SPS *(12.45 ms)* | **249,340.6 SPS** *(0.257 ms)* | 48.5× |
| 128 | 9,529.4 SPS *(13.43 ms)* | **488,768.8 SPS** *(0.262 ms)* | 51.3× |
| 256 | 17,090.4 SPS *(14.98 ms)* | **959,254.1 SPS** *(0.267 ms)* | 56.1× |

At `nworld=256`, physics takes only **0.267 ms/step** under a CUDA graph — meaning anything
slower than ~1M SPS is purely rendering or data-movement overhead.

---

## 2. Physics + Raytraced RGB: Baseline vs. Optimized (`n_substeps=1`, Shadows On)

All runs below execute full `mjw.step` physics + dynamic BVH refit + raytraced RGB shading
with all 3 studio lights casting shadows, on every step (`n_substeps=1`).

- **`warp`** captures a single fused CUDA graph (`step_and_render_graph`: `mjw.step` →
  `mjw.refit_bvh` → `mjw.render` → `packed_rgb_native`), zero-copy on GPU.
- **`warp-optix`** captures `step_graph` (`mjw.step`) and executes OptiX `refit_bvh` + `render`
  + `packed_rgb_native` directly on GPU (zero-copy; see OptiX graph note below).

### `128×128`

| `nworld` | `warp` Base | `warp` Opt | Gain | `warp-optix` Base | `warp-optix` Opt | Gain | OptiX / Warp |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 75.9 | **1,242.0** | 16.4× | 76.9 | **2,845.1** | 37.0× | 2.29× |
| 16 | 1,138.6 | **10,304.1** | 9.0× | 1,237.2 | **39,818.5** | 32.2× | 3.86× |
| 64 | 3,767.8 | **15,367.3** | 4.1× | 4,682.8 | **83,272.5** | 17.8× | 5.42× |
| 128 | 6,150.6 | **16,758.7** | 2.7× | 8,829.1 | **95,022.8** | 10.8× | 5.67× |
| 256 | 9,016.9 | **17,562.7** | 1.95× | 16,052.0 | **99,240.0** | 6.2× | 5.65× |
| 512 | — | **17,920.8** | — | — | **104,070.8** | — | 5.81× |
| 1024 | — | **18,112.3** | — | — | **106,084.1** | — | 5.86× |

### `256×256`

| `nworld` | `warp` Base | `warp` Opt | Gain | `warp-optix` Base | `warp-optix` Opt | Gain | OptiX / Warp |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 75.8 | **1,169.7** | 15.4× | 78.1 | **2,662.9** | 34.1× | 2.28× |
| 16 | 994.1 | **5,053.6** | 5.1× | 1,177.0 | **21,719.2** | 18.5× | 4.30× |
| 64 | 2,608.6 | **6,006.7** | 2.3× | 4,041.2 | **25,614.2** | 6.3× | 4.26× |
| 128 | 3,601.1 | **6,191.3** | 1.72× | 6,888.5 | **27,126.3** | 3.94× | 4.38× |
| 256 | — | **6,298.4** | — | — | **27,343.5** | — | 4.34× |

### `640×480`

| `nworld` | `warp` Base | `warp` Opt | Gain | `warp-optix` Base | `warp-optix` Opt | Gain | OptiX / Warp |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 73.9 | **1,055.2** | 14.3× | 77.0 | **2,312.6** | 30.0× | 2.19× |
| 16 | 719.0 | **1,938.4** | 2.7× | 995.2 | **5,768.5** | 5.8× | 2.98× |
| 64 | 1,307.0 | **2,039.3** | 1.56× | 2,491.4 | **6,120.3** | 2.46× | 3.00× |

### `1280×720`

| `nworld` | `warp` Base | `warp` Opt | Gain | `warp-optix` Base | `warp-optix` Opt | Gain | OptiX / Warp |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 68.9 | **658.5** | 9.6× | 72.1 | **1,320.4** | 18.3× | 2.01× |
| 8 | 331.0 | **834.7** | 2.5× | 454.9 | **2,002.3** | 4.4× | 2.40× |
| 16 | 459.9 | **847.9** | 1.84× | 713.8 | **2,102.4** | 2.95× | 2.48× |

---

## 3. RL & Multi-Modal Ablations (`mjrender.engine`)

Measuring the impact of shadows, multi-modal AOVs (depth, segmentation), host readback, and
multi-substep RL control (4 physics substeps per visual observation, e.g. 200 Hz physics / 50 Hz
policy) on 1× L4:

| Configuration | `warp` Sim SPS | `warp` Render FPS | `warp-optix` Sim SPS | `warp-optix` Render FPS |
| --- | ---: | ---: | ---: | ---: |
| `128×128`, `nw=256`, default (RGB, shadows on) | 17,568.5 | 17,568.5 | 98,248.7 | 98,248.7 |
| `128×128`, `nw=256`, `use_shadows=False` | 40,857.4 | 40,857.4 | **134,377.7** | **134,377.7** |
| `128×128`, `nw=256`, `exposure=1.0` (integer unpack) | 17,560.7 | 17,560.7 | 99,353.1 | 99,353.1 |
| `128×128`, `nw=256`, `RGB + Depth` (zero-copy view) | 17,453.5 | 17,453.5 | 95,565.0 | 95,565.0 |
| `128×128`, `nw=256`, `RGB + Depth + Seg` | 17,026.8 | 17,026.8 | 83,382.2 | 83,382.2 |
| `128×128`, `nw=256`, with PCIe `read_host()` | 14,873.1 | 14,873.1 | 60,622.0 | 60,622.0 |
| `128×128`, `nw=256`, `n_substeps=4` (shadows on) | 66,387.6 | 16,596.9 | 313,734.5 | 78,433.6 |
| `128×128`, `nw=512`, `n_substeps=4` (shadows on) | 69,542.5 | 17,385.6 | 362,178.7 | 90,544.7 |
| `128×128`, `nw=512`, `n_substeps=4` (shadows off) | 156,698.8 | 39,174.7 | 484,392.6 | 121,098.1 |
| `128×128`, `nw=1024`, `n_substeps=4` (shadows off) | 163,696.8 | 40,924.2 | **533,666.7** | **133,416.7** |
| `256×256`, `nw=256`, `use_shadows=False` | 13,334.3 | 13,334.3 | 38,438.3 | 38,438.3 |
| `256×256`, `nw=256`, `n_substeps=4` (shadows on) | 24,659.5 | 6,164.9 | 102,395.8 | 25,598.9 |

Key takeaways from the ablations:
1. **Zero-copy matters hugely at high SPS:** Adding per-step pinned PCIe `read_host()` at
   `128×128`, `nw=256` (~12.6 MB/step) slows `warp-optix` from **98.2k → 60.6k SPS**
   (`2.61 ms → 4.22 ms`, a **62% throughput penalty**). Keeping tensors GPU-resident and
   exporting via `mjrender.to_dlpack(...)` eliminates that bottleneck completely.
2. **Metric depth is nearly free:** Because single-camera `supersample=1` depth is returned as a
   zero-copy reshaped view directly over `render_context.depth_data`, enabling `render_depth=True`
   costs only **0.65%** on `warp` and **2.7%** on `warp-optix`.
3. **Shadows are the primary raytracing cost:** Disabling the 3-light shadow rays boosts `warp`
   by **2.33×** (17.6k → 40.9k SPS) and `warp-optix` by **1.37×** (98.2k → 134.4k SPS) at
   `128×128`, `nw=256`.
4. **4-substep RL scaling:** Amortizing one visual render across 4 CUDA-graphed physics steps
   reaches **533,667 sim SPS** (over half a million physics steps/sec) with 133k rendered
   `128×128` RGB frames/sec on a single L4 GPU.

---

## 4. Mitsuba 3 & Legacy Single-World CLI Benchmarks

### Mitsuba 3 (`cuda_ad_rgb`, 12-bounce path tracing + OptiX AI denoiser)

| Resolution & Samples | Baseline FPS | Optimized FPS | Speedup |
| --- | ---: | ---: | ---: |
| `1280×720`, 16 spp (10 frames, 2 warmup) | 4.87 FPS *(205.3 ms/f)* | **9.25 FPS** *(108.2 ms/f)* | **1.90×** |
| `256×256`, 8 spp (20 frames, 3 warmup) | 6.06 FPS *(165.0 ms/f)* | **14.60 FPS** *(68.5 ms/f)* | **2.41×** |
| `128×128`, 8 spp (20 frames, 3 warmup) | 6.17 FPS *(162.1 ms/f)* | **14.60 FPS** *(68.5 ms/f)* | **2.37×** |

### Legacy Single-World CLI (`mjrender benchmark`, `1280×720`, 30 frames, CPU `mj_forward` + host readback)

| Backend | Baseline FPS | Optimized FPS | Change |
| --- | ---: | ---: | ---: |
| `warp` (`--remote-warp`) | 428.3 FPS | **504.2 FPS** | **+17.7%** |
| `warp-optix` | 699.4 FPS | **709.8 FPS** | **+1.5%** |

---

## 5. Engineering Notes: What We Changed & Why

### A. Zero-Copy Batched `mujoco_warp` Engine ([`src/mjrender/engine.py`](src/mjrender/engine.py))
- **Direct attachment to `mujoco_warp`:** `mjrender.create_renderer(model, warp_model, warp_data, ...)`
  reads `warp_data.geom_xpos` / `geom_xmat` / `cam_xpos` / `cam_xmat` directly in GPU memory —
  no CPU `mj_forward`, no NumPy pose copies, no host staging.
- **CUDA graph capture with automatic fallback:**
  - Captures `step_graph` (`mjw.step`), `render_graph` (`mjw.refit_bvh` + `mjw.render` + unpack),
    and `step_and_render_graph` (fused single launch) after a warmup pass.
  - On `warp-optix==0.3.2` / OptiX 9.1, OptiX explicitly rejects recording into CUDA graphs
    (`RuntimeError: OptiX work cannot be recorded into CUDA graphs; call it outside wp.ScopedCapture`).
    `create_renderer` detects this gracefully, retains `step_graph` (eliminating the ~12 ms/step
    eager physics bottleneck), and executes OptiX `refit_bvh` + `render` outside capture.
- **4D GPU-resident outputs & DLPack:** Warp kernels support `ndim <= 4`, so batched multi-world
  multi-camera buffers use contiguous `(nworld * ncam, H, W, 3)` RGB `uint8`, `(nworld * ncam, H, W)`
  depth `float32`, and `(nworld * ncam, H, W, 2)` seg `int32` layouts (equivalent to
  `(nworld, H, W, ...)` when `ncam == 1`), exported zero-copy via `mjrender.to_dlpack(...)` into
  PyTorch / JAX / CuPy.
- **Specialized native unpack kernels ([`src/mjrender/pixels.py`](src/mjrender/pixels.py)):**
  Added `packed_rgb_native`, `packed_rgb_native_unit` (pure bit-shift unpack for `exposure=1.0`),
  `packed_rgb_batch`, `extract_depth_batch`, and `extract_seg_batch`. Also wired `packed_rgb_native`
  and CUDA render-graph capture into the legacy CLI adapter (`src/mjrender/backends/mujoco_warp.py`).

### B. Mitsuba 3 GPU Scene Updates & Safety ([`src/mjrender/backends/mitsuba.py`](src/mjrender/backends/mitsuba.py))
- **Problem:** In the baseline worker, `_worker_apply_frame` transformed all 38 meshes every frame
  on CPU in NumPy (`vertices @ rot.T + pos`), uploaded them to CUDA, and allocated fresh tonemap
  buffers per frame — imposing a ~155 ms/frame fixed floor even at `128×128`.
- **Fix:**
  1. Upload local mesh vertices and normals once to GPU in `_worker_build_scene` and seed
     `last_transforms` from frame 0.
  2. Skip unchanged static shapes on every frame (floor, tabletop props).
  3. Transform only moving robot link meshes on GPU via Warp (`transform_mesh_vertices` /
     `transform_mesh_normals`), synchronize Warp before handing buffers to Dr.Jit via zero-copy
     `mi.Float(wp_array)` (`drjit.cuda.ad.Float`).
  4. Reuse pre-allocated GPU `tonemap_output` and pinned `tonemap_host` buffers.
  5. Pre-flight check `/usr/share/nvidia/nvoptix.bin` before instantiating `mi.OptixDenoiser` so
     environments without OptiX denoiser weights raise a clear Python `RuntimeError` instead of
     terminating with an uncatchable C++ `SIGABRT`.

### C. Remote Diagnostics
- Distinguished SSH exit code `255` (unreachable host / stopped VM) from missing `uv` across
  `mujoco_warp.py`, `mitsuba.py`, and `ovrtx.py`.
- Improved `ovrtx.py` stream-handshake failure diagnostics to include the remote worker exit code
  when stderr is empty.

---

## 6. Remaining Bottlenecks & Next Optimization Opportunities

1. **OptiX CUDA graph capture:** Once upstream `warp-optix` / OptiX supports graph capture for
   IAS refit and launch, `engine.py` will automatically capture `step_and_render_graph` for
   `warp-optix` as well, shaving ~80–120 µs/iter off small-batch (`nw <= 16`) latency.
2. **Mitsuba per-frame OptiX GAS rebuild (~68 ms floor):** Even after removing CPU mesh
   transforms, Mitsuba's `parameters.update()` rebuilds triangle acceleration structures when
   `vertex_positions` change. Switching moving rigid links to Mitsuba rigid transforms (when
   supported without vertex deformation) or instanced rigid transforms could drop `128×128`
   Mitsuba frame times from ~68 ms toward <10 ms.
3. **In-process `mujoco_warp` → Mitsuba / `ovrtx` bridge:** Connecting `warp_data.geom_xpos` /
   `geom_xmat` directly to Mitsuba via Warp + Dr.Jit (without JSON/SSH bundles) enables
   GPU-native photorealistic RL/VLA data generation on the same GPU process.
4. **FP16/BF16 NCHW fused unpack kernel:** For PyTorch/JAX vision encoders, adding an optional
   fused unpack + normalize (`float16` / `bfloat16`, `(B, 3, H, W)`) kernel directly from packed
   `uint32` avoids an extra memory pass in training loops.
5. **Multi-GPU sharding:** Scaling `mjrender.engine` across 4× or 8× L4/L40S/RTX PRO 6000 GPUs
   scales linearly per GPU (`nworld=512–1024` per GPU already saturates one L4's RT cores).

---

## Reproducing

```bash
# Sync remote runtimes on render-host (NVIDIA L4 / RTX with driver R590+)
uv run mjrender setup --backend warp --remote-warp --host render-host
uv run mjrender setup --backend warp-optix --host render-host
uv run mjrender setup --backend mitsuba --host render-host

# Legacy CLI benchmarks
uv run mjrender benchmark --backend warp --remote-warp --host render-host --frames 30
uv run mjrender benchmark --backend warp-optix --host render-host --frames 30
uv run mjrender benchmark --backend mitsuba --host render-host --frames 10 --samples 16
```
