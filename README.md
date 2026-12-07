# mjrender

Fast, zero-copy renderer integrations for the `mujoco_warp` physics engine.

Currently evaluates six rendering pipelines on one deterministic Franka FR3 scene
defined in [`src/mjrender/scene.py`](src/mjrender/scene.py).

[![Six-backend zoomed comparison & split-screen wipe](videos/all_tiled_preview.gif)](videos/all_tiled.mp4)

<details>
<summary>Full-resolution 1920×1080 side-by-side comparison (24-bit PNG, no GIF dithering)</summary>

[![Full-resolution six-backend comparison](videos/renderer_comparison.png)](videos/renderer_comparison.png)

</details>

Clips (1280×720, 24 FPS, 30 s): [OpenGL](videos/mujoco_opengl.mp4) ·
[Warp](videos/mujoco_warp.mp4) · [Warp + OptiX](videos/mujoco_warp_optix.mp4) ·
[Blender](videos/blender.mp4) · [ovrtx](videos/ovrtx.mp4) ·
[Mitsuba](videos/mitsuba.mp4) · [Tiled 6-way](videos/all_tiled.mp4)
*(MP4s use Git LFS; run `git lfs pull` after cloning. SPS badges show `128×128` mesh throughput with `mujoco_warp` physics on 1× RTX PRO 6000; see [BENCHMARK.md](BENCHMARK.md).)*

## Setup

Requires Python 3.12–3.14 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/tkelestemur/mjrender.git
cd mjrender
uv sync --locked
uv run mjrender still --backend opengl --output outputs/opengl.png
```

### Backends

| Backend | Execution | Notes |
| --- | --- | --- |
| `opengl` | Local MuJoCo OpenGL | Set `MUJOCO_GL=egl` on headless Linux |
| `warp` | Local CUDA/CPU, or SSH (`--remote-warp`) | Direct-light Warp renderer; GPU RGB8 readback |
| `warp-optix` | Remote Linux CUDA/OptiX over SSH | Requires NVIDIA driver R590+ (OptiX 9.1) |
| `blender` | Local external Blender 5.3 subprocess | Set `BLENDER_BIN` if not in default path |
| `ovrtx` | Remote Linux RTX over SSH | `pathtraced` / `realtime` / `minimal` modes + AOVs (`libopengl0` on Ubuntu) |
| `mitsuba` | Remote Linux CUDA/OptiX over SSH | 12-bounce CUDA path tracer with guided denoising |

To prepare remote Linux GPU workers (`uv` and `rsync` required on the host):

```bash
export MJRENDER_HOST=render-host
uv run mjrender setup --backend warp --remote-warp
uv run mjrender setup --backend warp-optix
uv run mjrender setup --backend ovrtx
uv run mjrender setup --backend mitsuba
uv run mjrender status
```

Frozen remote environments live in [`runtime/`](runtime/).

## Python API (zero-copy `mujoco_warp`)

Attach a batched GPU renderer (`backend="warp"`, `"warp-optix"`, or `"ovrtx"`) directly to an
existing `mujoco_warp` simulation with CUDA-graph physics stepping and zero-copy DLPack outputs:

```python
import mujoco_warp as mjw
import warp as wp
import mjrender
from mjrender.scene import create_model_and_data

model, host_data = create_model_and_data(128, 128)
warp_model = mjw.put_model(model)
warp_data = mjw.put_data(model, host_data, nworld=256)

renderer = mjrender.create_renderer(
    model,
    warp_model,
    warp_data,
    backend="warp-optix",
    width=128,
    height=128,
    render_depth=True,
)
obs = mjrender.step_and_render(renderer, n_substeps=1)
rgb_dlpack = mjrender.to_dlpack(obs["rgb"])  # (256, 128, 128, 3) uint8 on GPU
depth_dlpack = mjrender.to_dlpack(obs["depth"])  # (256, 128, 128) float32 view on GPU
```

## Usage

All backends share `still`, `live`, `record`, and `benchmark` subcommands (default `1280x720`):

```bash
# Single frame, live view, or video
uv run mjrender still --backend blender --samples 256 --output outputs/blender.png
uv run mjrender live --backend warp
uv run mjrender record --backend warp-optix --duration 30 --fps 24 --output outputs/warp-optix.mp4

# 6-way synchronized comparison video (3840x1440)
uv run mjrender record --backend all --duration 30 --fps 24 --samples 32 --output outputs/all_tiled.mp4

# ovrtx with synchronized AOVs
uv run mjrender still --backend ovrtx --samples 256 \
  --aov depth --aov normals --aov albedo --aov semantic --aov instance \
  --aov-output-dir outputs/ovrtx_aovs --output outputs/ovrtx.png

# Benchmarks
uv run mjrender benchmark --backend all --frames 10 --samples 32 --output outputs/benchmark.json
uv run mjrender-throughput --host render-host
```

## Documentation

- [L4 & RTX PRO 6000 Physics + Rendering Benchmarks](BENCHMARK.md)
- [Backend parity & intentional differences](docs/backend-parity.md)
- [Benchmarking & multi-GPU throughput](docs/benchmarking.md)
- [Optional Cosmos 3 generative post-processing](docs/cosmos3.md)
- [Third-party assets & licenses](THIRD_PARTY.md)

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q -m "not integration and not gpu and not remote"
```

## License

[Apache-2.0](LICENSE). Vendored Franka FR3 assets are from MuJoCo Menagerie (see [THIRD_PARTY.md](THIRD_PARTY.md)).
