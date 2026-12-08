# Benchmarking

Benchmarks separate rendering from video encoding and SSH artifact transfer:

```bash
uv run mjrender benchmark --backend opengl --frames 30
uv run mjrender benchmark --backend warp --frames 30
uv run mjrender benchmark --backend ovrtx --host render-host \
  --frames 30 --samples 32
uv run mjrender benchmark --backend all --host render-host \
  --frames 3 --samples 32 --output outputs/benchmark.json
```

The multi-GPU scaling harness runs the same 1280x720 scene:

```bash
uv run mjrender-throughput --host render-host
```

## Measurement contract

Initialization, dependency setup, shader compilation, warmup, video encoding, and SSH
transfer are excluded. `throughput_fps` measures completed images through each
backend's normal result API. For Warp, Warp + OptiX, and ovrtx it includes GPU-to-host RGB
transfer. Renderer-call timing may also be reported when asynchronous mapping makes the
distinction useful.

Warp measurements now include device-side exposure/quantization and RGB8 readback,
including the batched throughput path. Native resolution is the default; optional
supersampling is GPU box-filtered before readback. Do not compare these timings to
older recordings that downloaded float RGB and used CPU exposure and Lanczos resizing.

The unified `--warmup` count is executed before measured frames.

Video results distinguish `video_fps`, the encoded timeline rate, from `render_fps`,
the measured production throughput. They must not be combined into an ambiguous `fps`
field.

The harness scales backends according to their execution models:

- OpenGL uses independent headless EGL contexts.
- Warp and warp-optix batch multiple worlds per GPU using the same `--warp-batches`
  sweep. OptiX uses its isolated runtime and rejects traversal fallback. These are
  direct-light renderers; the shared path-tracing sample count does not apply.
- ovrtx uses GPU-pinned tiled render products.

These are pipeline-throughput measurements, not equal-perceptual-quality comparisons.
Always record resolution, samples, bounce depth, denoiser, device model, GPU count,
driver, renderer versions, worker count, batch size, warmup, and measured frame count.

## Publication

Do not commit generated benchmark reports. NVIDIA ovrtx is governed by terms that can
restrict third-party disclosure of benchmark and competitive-performance data. Review
[THIRD_PARTY.md](../THIRD_PARTY.md) and obtain any necessary permission before
publishing results.
