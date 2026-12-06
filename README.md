# mjrender

Fast, zero-copy renderer integrations for the `mujoco_warp` physics engine.

Currently evaluates six rendering pipelines on one deterministic Franka FR3 scene
defined in [`src/mjrender/scene.py`](src/mjrender/scene.py).

[![Six-backend comparison](videos/all_tiled_preview.gif)](videos/all_tiled.mp4)

Clips (1280×720, 24 FPS, 30 s): [OpenGL](videos/mujoco_opengl.mp4) ·
[Warp](videos/mujoco_warp.mp4) · [Warp + OptiX](videos/mujoco_warp_optix.mp4) ·
[Blender](videos/blender.mp4) · [ovrtx](videos/ovrtx.mp4) ·
[Mitsuba](videos/mitsuba.mp4) · [Tiled 6-way](videos/all_tiled.mp4)
*(MP4s use Git LFS; run `git lfs pull` after cloning.)*

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/):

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
| `ovrtx` | Remote Linux RTX over SSH | `pathtraced` / `realtime` modes + AOVs (`libopengl0` on Ubuntu) |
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
