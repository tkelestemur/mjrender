# MuJoCo Warp + OptiX runtime

This frozen Python 3.12, Linux x86-64 environment powers `--backend warp-optix`
(isolated to Python 3.12 because upstream `warp-optix==0.3.2` currently publishes
`cp312` wheels only; the host/client can run Python 3.12–3.14).
It installs `warp-optix==0.3.2` / `pyoptix==9.1.2` alongside `mujoco-warp==4.1.0`
from PyPI.

Shared packages remain on the same published versions as `runtime/warp`. Setup and
status verify the pinned package versions and create an actual OptiX context.
Rendering rejects upstream fallback.

From the repository root:

```bash
uv run mjrender setup --backend warp-optix --host render-host
uv run mjrender status --backend warp-optix --host render-host
uv run mjrender still --backend warp-optix --host render-host \
  --width 320 --height 180 --supersample 1 --output outputs/warp-optix.png
```

The remote root is `~/.cache/mjrender_warp_optix`, separate from ordinary
Warp's environment. NVIDIA driver R590 or newer supporting CUDA and OptiX 9.1 is required;
the CUDA Toolkit and OptiX SDK are not separately needed. Installation and rendering
run on the remote Linux host, not the macOS orchestrator.

Refresh the lock independently:

```bash
uv lock --project runtime/warp-optix
```

Local checks cover dependency resolution, orchestration, fallback rejection, and
the pinned source's ordinary CPU rendering path. OptiX stills, short recordings,
headless live streams, and 1-/2-world batches have also passed smoke checks on an
NVIDIA L4 with driver 595.99.02.
