# AGENTS.md

## Project scope

`mjrender` builds fast, zero-copy renderer integrations for the `mujoco_warp` physics
engine and evaluates rendering pipelines on one deterministic Franka FR3 robot scene.
Keep the code and tooling small; avoid adding release automation, distribution support,
or application frameworks. Keep renderer inputs equivalent so that output differences
reflect rendering quality and performance, not different geometry, animation, cameras,
materials, or lighting.

The canonical environment is assembled with MuJoCo `MjSpec` in `src/mjrender/scene.py`.
The six regular backends are MuJoCo OpenGL (`opengl`), MuJoCo Warp (`warp`), Warp +
OptiX (`warp-optix`), Blender Cycles (`blender`), remote NVIDIA ovrtx (`ovrtx`), and
remote Mitsuba 3 (`mitsuba`). Cosmos 3 is an optional generative post-process, not
another renderer.

## Repository layout

- `src/mjrender/engine.py`: zero-copy batched `mujoco_warp` GPU renderer API (`create_renderer`, `render`, `step_and_render`, `to_dlpack`, `read_host`, `destroy_renderer`).
- `src/mjrender/ovrtx_engine.py`: zero-copy batched `mujoco_warp` → `ovstage` (`PointInstancer` + GPU Fabric) → `ovrtx` multi-environment GPU engine.
- `src/mjrender/scene.py`: canonical `MjSpec` scene, materials, lights, and trajectories.
- `src/mjrender/scene_bundle.py`, `geometry.py`: renderer-neutral scene export and mesh helpers.
- `src/mjrender/registry.py`: single source of truth for backend names, modules, titles, and capabilities.
- `src/mjrender/backends/`: renderer adapters and isolated worker entry points.
- `src/mjrender/cli.py`: CLI argument parsing, validation, and command dispatch.
- `src/mjrender/workflows/`: multi-backend tiled recording (`tiled.py`) and Cosmos 3 (`cosmos3.py`).
- `src/mjrender/benchmarks/throughput.py`: multi-GPU steady-state throughput harness.
- `src/mjrender/pixels.py`, `media.py`, `remote.py`, `processes.py`: device RGB kernels, encoding/display, SSH/rsync/cleanup, and subprocess supervision.
- `runtime/`: frozen Linux worker environments (`warp`, `warp-optix`, `mitsuba`, `ovrtx`) and `cosmos/manifest.toml`.
- `docs/`: detailed notes on backend parity, benchmarking, and Cosmos 3.
- `tests/`: unit and marked `integration`, `gpu`, and `remote` pytest suites.
- `third_party/`, `videos/`: vendored FR3 assets and Git-LFS curated comparison videos with `videos/manifest.json`.

## Development environment

- Supports Python 3.12, 3.13, and 3.14 via the checked-in uv lockfile: `uv sync --locked`
  (`runtime/warp-optix` stays on Python 3.12 in its isolated worker venv because upstream
  `warp-optix==0.3.2` currently publishes `cp312` wheels only).
- Run Python tools through `uv run` so they use the managed environment.
- Keep shared dependency versions aligned between root `uv.lock` and `runtime/*/uv.lock`,
  and keep version constants in `mitsuba.py`, `ovrtx.py`, and `cosmos3.py` in sync with
  their runtime pins (enforced by `tests/test_dependencies.py`).
- Blender is an external application and runs the `mjrender.backends.blender`
  worker with its bundled, version-matched Python API. Do not install a mismatched `bpy`
  wheel into the uv environment.
- Linux CUDA/RTX rendering, remote benchmarks, and Cosmos 3 use a configurable SSH host.
  Documentation and tests must use the neutral `render-host` placeholder and must not
  expose maintainer hostnames, IPs, or local paths. Keep model caches, downloaded
  runtimes, and generated build products outside Git.

## Architecture and coding rules

- Prefer small module-level functions. Do not introduce application classes or other
  object-oriented abstractions.
- Treat `src/mjrender/scene.py` as the source of truth for robot pose, props,
  materials, lighting, floor scale, camera intrinsics, and orbit trajectory.
- Keep the default output at 1280x720 unless a caller explicitly overrides it, and
  preserve the close, two-orbit camera trajectory for recorded videos.
- Keep `src/mjrender/registry.py` as the single registry for backend metadata.
- Backend adapters should expose the same functional surface where applicable:
  `backend_status`, `render_frame`, `render_still`, `render_live`, `record_video`, and
  `benchmark`.
- Keep CLI parsing and dispatch in `src/mjrender/cli.py`, multi-backend and
  generative workflows in `src/mjrender/workflows/`, and backend-specific
  implementation in `src/mjrender/backends/`.
- Keep Blender subprocesses and remote renderer workers isolated. Do not move Blender
  rendering into the uv interpreter.
- Fail explicitly rather than silently falling back: `warp-optix` must reject fallback to
  ordinary `warp`, and CUDA tiled FFmpeg composition must report errors rather than
  silently switching to CPU filters.
- Keep labels and frame timing synchronized in tiled comparison videos. Keep `video_fps`
  (encoded timeline rate) distinct from `render_fps` (measured throughput) in results.
- Treat ovrtx `pathtraced` and `realtime` as explicit modes of one backend. When
  path-traced RGB is requested with auxiliary outputs, keep RGB on the converged
  path-tracing product and use a synchronized real-time annotation product for AOVs.

## Renderer parity

- A backend translation must preserve canonical geometry, transforms, materials, camera
  motion, checker-tile scale, sky, and the key/fill/rim light rig.
- Small exposure, light-unit, or color-response compensation is acceptable only to match
  perceived light levels. Document intentional backend-specific deviations in
  `docs/backend-parity.md` and summarize them in `README.md`.
- Do not improve one renderer by silently changing its scene content or framing.
- Prefer high-quality settings for final examples, but keep sample counts and other
  quality controls configurable for iteration and benchmarks.

## Validation

Before committing a change, run the CI checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q -m "not integration and not gpu and not remote"
```

Run `uv run pytest -q` (or targeted `integration`, `gpu`, or `remote` tests) when those
environments are available.

For renderer changes, also run the smallest relevant still or short video smoke test.
For orchestration changes, verify both an individual backend path and `--backend all`.
Do not claim a remote backend or GPU path works unless its command and returned artifact
were actually checked.

## Assets, security, and generated files

- Preserve the MuJoCo Menagerie provenance, pinned commit, and Apache-2.0 license files
  under `third_party/`. Avoid gratuitous edits to vendored FR3 assets.
- Keep curated example videos in `videos/` (MP4 files use Git LFS). Do not replace them
  unless a task requires a newly verified example; when updated, keep
  `videos/manifest.json` sizes and SHA-256 digests in sync and never leave local absolute
  paths (`/Users/`, `/home/`, `/private/`) in checked-in metadata.
- Never commit `.venv`, `build`, `outputs`, caches, rendered frame sequences, generated
  benchmark reports, downloaded Blender/ovrtx distributions, model weights, access
  tokens, or credentials.
- The Cosmos service must remain loopback-only on its remote host. Do not expose its API
  publicly or add secrets to command-line examples.

## Documentation

Update `README.md` and the relevant docs under `docs/` (`docs/backend-parity.md`,
`docs/benchmarking.md`, `docs/cosmos3.md`) whenever commands, defaults, backend
availability, remote host setup, parity compensations, or performance behavior changes.
Keep examples executable from the repository root. Review `THIRD_PARTY.md` before
publishing benchmark results.
