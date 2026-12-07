"""Zero-copy, batched GPU renderer integration for mujoco_warp simulations.

All physics state (``warp_model``, ``warp_data``) and rendered outputs (RGB, depth,
segmentation) stay resident on GPU as Warp arrays exportable via zero-copy DLPack.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Sequence

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from mjrender.defaults import DEFAULT_HEIGHT, DEFAULT_WIDTH
from mjrender.pixels import (
    extract_depth_batch,
    extract_seg_batch,
    packed_rgb_batch,
    packed_rgb_native,
    packed_rgb_native_unit,
    read_rgb,
    rgb_host_buffer,
)

DEFAULT_WARP_EXPOSURE = 0.42
_SUPPORTED_BACKENDS = ("warp", "warp-optix", "ovrtx")


def _resolve_cameras(model: mujoco.MjModel, cameras: Sequence[int | str] | None) -> list[int]:
    if cameras is None:
        if model.ncam == 0:
            raise ValueError("Model has no cameras; add at least one camera to render")
        return list(range(model.ncam))
    indices: list[int] = []
    for entry in cameras:
        if isinstance(entry, str):
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, entry)
            if cam_id < 0:
                raise ValueError(f"Camera {entry!r} not found in model")
            indices.append(int(cam_id))
        else:
            cam_id = int(entry)
            if not 0 <= cam_id < model.ncam:
                raise ValueError(f"Camera index {cam_id} out of range (ncam={model.ncam})")
            indices.append(cam_id)
    if not indices:
        raise ValueError("cameras must contain at least one camera")
    return indices


def _resolve_ray_backend(backend: str, device) -> tuple[str, dict[str, object]]:
    if backend not in _SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported engine backend {backend!r}; expected {_SUPPORTED_BACKENDS}")
    ray_backend = "optix" if backend == "warp-optix" else "warp"
    if ray_backend == "warp":
        return ray_backend, {}
    if not device.is_cuda:
        raise RuntimeError(
            "backend='warp-optix' requires a CUDA GPU; silent fallback to CPU/Warp is disabled"
        )
    if "backend" not in inspect.signature(mjw.create_render_context).parameters:
        raise RuntimeError(
            "Installed mujoco-warp does not expose RenderContext backend selection for OptiX"
        )
    try:
        importlib.import_module("warp_optix")
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"warp-optix could not initialize: {exc}. Requires warp-optix and NVIDIA driver R590+."
        ) from exc
    return ray_backend, {"backend": "optix"}


def _launch_unpack(renderer: dict[str, object]) -> None:
    rc = renderer["render_context"]
    device = renderer["device"]
    nworld = renderer["nworld"]
    ncam = renderer["ncam"]
    width = renderer["width"]
    height = renderer["height"]
    render_width = renderer["render_width"]
    supersample = renderer["supersample"]
    exposure = renderer["exposure"]
    cam_array = renderer["camera_indices_wp"]

    if renderer["render_rgb"]:
        if supersample == 1 and abs(exposure - 1.0) < 1e-6:
            wp.launch(
                packed_rgb_native_unit,
                dim=(nworld, ncam, height, width),
                inputs=[rc.rgb_data, rc.rgb_adr, cam_array, ncam, width],
                outputs=[renderer["rgb"]],
                device=device,
            )
        elif supersample == 1:
            wp.launch(
                packed_rgb_native,
                dim=(nworld, ncam, height, width),
                inputs=[rc.rgb_data, rc.rgb_adr, cam_array, ncam, width, exposure],
                outputs=[renderer["rgb"]],
                device=device,
            )
        else:
            wp.launch(
                packed_rgb_batch,
                dim=(nworld, ncam, height, width),
                inputs=[
                    rc.rgb_data,
                    rc.rgb_adr,
                    cam_array,
                    ncam,
                    render_width,
                    supersample,
                    exposure,
                ],
                outputs=[renderer["rgb"]],
                device=device,
            )

    if renderer["render_depth"] and not renderer["depth_is_view"]:
        wp.launch(
            extract_depth_batch,
            dim=(nworld, ncam, height, width),
            inputs=[rc.depth_data, rc.depth_adr, cam_array, ncam, render_width, supersample],
            outputs=[renderer["depth"]],
            device=device,
        )

    if renderer["render_seg"] and not renderer["seg_is_view"]:
        wp.launch(
            extract_seg_batch,
            dim=(nworld, ncam, height, width),
            inputs=[rc.seg_data, rc.seg_adr, cam_array, ncam, render_width, supersample],
            outputs=[renderer["seg"]],
            device=device,
        )


def _render_eager(renderer: dict[str, object]) -> None:
    mjw.refit_bvh(renderer["warp_model"], renderer["warp_data"], renderer["render_context"])
    mjw.render(renderer["warp_model"], renderer["warp_data"], renderer["render_context"])
    _launch_unpack(renderer)


def _try_capture_graph(fn, device):
    if not device.is_cuda:
        return None
    try:
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            fn()
        return capture.graph
    except Exception:
        return None


def _outputs_dict(renderer: dict[str, object]) -> dict[str, wp.array]:
    outputs: dict[str, wp.array] = {}
    if renderer["render_rgb"]:
        outputs["rgb"] = renderer["rgb"]
    if renderer["render_depth"]:
        outputs["depth"] = renderer["depth"]
    if renderer["render_seg"]:
        outputs["seg"] = renderer["seg"]
    return outputs


def create_renderer(
    model: mujoco.MjModel,
    warp_model,
    warp_data,
    *,
    backend: str = "warp",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    cameras: Sequence[int | str] | None = None,
    render_rgb: bool = True,
    render_depth: bool = False,
    render_seg: bool = False,
    supersample: int = 1,
    exposure: float = DEFAULT_WARP_EXPOSURE,
    use_textures: bool = True,
    use_shadows: bool = True,
    use_ambient_lighting: bool = True,
    render_skybox: bool = True,
    enable_backface_culling: bool = True,
    enable_specular: bool = True,
    enable_emission: bool = True,
    enable_per_light_ambient: bool = True,
    enabled_geom_groups: Sequence[int] = (0, 1, 2),
    capture_graph: bool = True,
    capture_physics_graph: bool = True,
    render_mode: str = "minimal",
    samples: int = 1,
    denoise: bool = False,
    max_bounces: int = 1,
    env_spacing: float | None = None,
) -> dict[str, object]:
    """Create a zero-copy GPU renderer attached directly to an existing mujoco_warp state."""
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError(f"width and height must be positive, got {width}x{height}")
    if int(warp_data.nworld) < 1:
        raise ValueError(f"warp_data.nworld must be at least 1, got {warp_data.nworld}")
    if backend == "ovrtx":
        if not render_rgb or render_depth or render_seg:
            raise ValueError(
                "backend='ovrtx' currently supports render_rgb=True only "
                "(render_depth and render_seg are not yet implemented for batched ovrtx)"
            )
        from mjrender.ovrtx_engine import create_ovrtx_renderer

        camera_ids = _resolve_cameras(model, cameras)
        if len(camera_ids) != 1:
            raise ValueError("backend='ovrtx' currently supports a single camera per world")
        return create_ovrtx_renderer(
            model,
            warp_model,
            warp_data,
            width=width,
            height=height,
            camera_id=camera_ids[0],
            render_mode=render_mode,
            use_shadows=use_shadows,
            samples=samples,
            denoise=denoise,
            max_bounces=max_bounces,
            env_spacing=env_spacing,
            enabled_geom_groups=enabled_geom_groups,
            capture_physics_graph=capture_physics_graph,
        )
    if supersample < 1:
        raise ValueError("supersample must be at least 1")
    if not (render_rgb or render_depth or render_seg):
        raise ValueError("At least one of render_rgb, render_depth, or render_seg must be True")

    wp.init()
    device = warp_data.geom_xpos.device
    ray_backend, backend_options = _resolve_ray_backend(backend, device)
    camera_ids = _resolve_cameras(model, cameras)
    nworld = int(warp_data.nworld)
    ncam = len(camera_ids)
    render_width = int(width) * int(supersample)
    render_height = int(height) * int(supersample)

    cam_active = [idx in camera_ids for idx in range(model.ncam)]
    with wp.ScopedDevice(device):
        render_context = mjw.create_render_context(
            model,
            nworld=nworld,
            cam_res=(render_width, render_height),
            render_rgb=render_rgb,
            render_depth=render_depth,
            render_seg=render_seg,
            use_textures=use_textures,
            use_shadows=use_shadows,
            use_ambient_lighting=use_ambient_lighting,
            enabled_geom_groups=list(enabled_geom_groups),
            cam_active=cam_active,
            render_skybox=render_skybox,
            enable_backface_culling=enable_backface_culling,
            enable_specular=enable_specular,
            enable_emission=enable_emission,
            enable_per_light_ambient=enable_per_light_ambient,
            **backend_options,
        )
        if ray_backend == "optix" and getattr(render_context, "backend", None) != "optix":
            raise RuntimeError(
                "MuJoCo Warp fell back from OptiX to Warp; refusing silent fallback."
            )

        # Map requested camera ids to active camera slots inside RenderContext.
        active_order = [idx for idx, active in enumerate(cam_active) if active]
        slot_by_cam = {cam_id: slot for slot, cam_id in enumerate(active_order)}
        camera_slots = [slot_by_cam[cam_id] for cam_id in camera_ids]
        camera_indices_wp = wp.array(camera_slots, dtype=wp.int32, device=device)

        batch = nworld * ncam
        rgb = (
            wp.empty((batch, height, width, 3), dtype=wp.uint8, device=device)
            if render_rgb
            else None
        )
        can_view_single_cam = (
            ncam == 1
            and supersample == 1
            and camera_slots == [0]
            and render_depth
            and render_context.depth_data.shape == (nworld, height * width)
            and int(render_context.depth_adr.numpy()[0]) == 0
        )
        if render_depth:
            if can_view_single_cam:
                depth = render_context.depth_data.reshape((batch, height, width))
                depth_is_view = True
            else:
                depth = wp.empty((batch, height, width), dtype=wp.float32, device=device)
                depth_is_view = False
        else:
            depth = None
            depth_is_view = False

        if render_seg:
            seg = wp.empty((batch, height, width, 2), dtype=wp.int32, device=device)
            seg_is_view = False
        else:
            seg = None
            seg_is_view = False

    renderer: dict[str, object] = {
        "backend": backend,
        "ray_backend": ray_backend,
        "device": device,
        "model": model,
        "warp_model": warp_model,
        "warp_data": warp_data,
        "render_context": render_context,
        "nworld": nworld,
        "ncam": ncam,
        "camera_ids": tuple(camera_ids),
        "camera_indices_wp": camera_indices_wp,
        "width": int(width),
        "height": int(height),
        "render_width": render_width,
        "render_height": render_height,
        "supersample": int(supersample),
        "exposure": float(exposure),
        "render_rgb": bool(render_rgb),
        "render_depth": bool(render_depth),
        "render_seg": bool(render_seg),
        "rgb": rgb,
        "depth": depth,
        "depth_is_view": depth_is_view,
        "seg": seg,
        "seg_is_view": seg_is_view,
        "rgb_host": None,
        "capture_physics_graph": bool(capture_physics_graph),
        "physics_graph_attempted": False,
        "step_graph": None,
        "render_graph": None,
        "step_and_render_graph": None,
    }

    if device.is_cuda and capture_graph:
        # Warm up and capture only the read-only render path here so create_renderer never
        # mutates the caller's warp_data physics state; physics graphs capture lazily on the
        # first step_and_render call.
        with wp.ScopedDevice(device):
            _render_eager(renderer)
            wp.synchronize_device(device)
        renderer["render_graph"] = _try_capture_graph(lambda: _render_eager(renderer), device)

    return renderer


def render(renderer: dict[str, object], *, sync: bool = False) -> dict[str, wp.array]:
    """Render the current GPU ``warp_data`` state in place with zero host copies."""
    if renderer.get("backend") == "ovrtx":
        from mjrender.ovrtx_engine import render_ovrtx

        return render_ovrtx(renderer, sync=sync)
    device = renderer["device"]
    with wp.ScopedDevice(device):
        graph = renderer["render_graph"]
        if graph is not None:
            wp.capture_launch(graph)
        else:
            _render_eager(renderer)
        if sync and device.is_cuda:
            wp.synchronize_device(device)
    return _outputs_dict(renderer)


def _ensure_physics_graphs(renderer: dict[str, object]) -> None:
    """Capture CUDA physics (and fused step+render) graphs lazily after the first eager step."""
    device = renderer["device"]
    if (
        not device.is_cuda
        or not renderer.get("capture_physics_graph")
        or renderer.get("physics_graph_attempted")
    ):
        return
    renderer["physics_graph_attempted"] = True
    warp_model = renderer["warp_model"]
    warp_data = renderer["warp_data"]
    wp.synchronize_device(device)
    renderer["step_graph"] = _try_capture_graph(lambda: mjw.step(warp_model, warp_data), device)
    if renderer.get("backend") != "ovrtx" and renderer["render_graph"] is not None:
        renderer["step_and_render_graph"] = _try_capture_graph(
            lambda: (mjw.step(warp_model, warp_data), _render_eager(renderer)),
            device,
        )


def step_and_render(
    renderer: dict[str, object],
    *,
    n_substeps: int = 1,
    sync: bool = False,
) -> dict[str, wp.array]:
    """Advance physics ``n_substeps`` times on GPU and render the updated scene zero-copy."""
    if n_substeps < 1:
        raise ValueError("n_substeps must be at least 1")
    device = renderer["device"]
    warp_model = renderer["warp_model"]
    warp_data = renderer["warp_data"]

    with wp.ScopedDevice(device):
        needs_warmup = (
            device.is_cuda
            and bool(renderer.get("capture_physics_graph"))
            and not bool(renderer.get("physics_graph_attempted"))
        )
        if needs_warmup:
            for _ in range(n_substeps):
                mjw.step(warp_model, warp_data)
            _ensure_physics_graphs(renderer)
            if renderer.get("backend") == "ovrtx":
                from mjrender.ovrtx_engine import render_ovrtx

                return render_ovrtx(renderer, sync=sync)
            render_graph = renderer["render_graph"]
            if render_graph is not None:
                wp.capture_launch(render_graph)
            else:
                _render_eager(renderer)
            if sync and device.is_cuda:
                wp.synchronize_device(device)
            return _outputs_dict(renderer)

        step_graph = renderer["step_graph"]
        fused_graph = renderer["step_and_render_graph"]
        render_graph = renderer["render_graph"]
        if renderer.get("backend") == "ovrtx":
            for _ in range(n_substeps):
                if step_graph is not None:
                    wp.capture_launch(step_graph)
                else:
                    mjw.step(warp_model, warp_data)
            from mjrender.ovrtx_engine import render_ovrtx

            return render_ovrtx(renderer, sync=sync)
        if n_substeps == 1 and fused_graph is not None:
            wp.capture_launch(fused_graph)
        else:
            prefix_steps = n_substeps - 1 if fused_graph is not None else n_substeps
            for _ in range(prefix_steps):
                if step_graph is not None:
                    wp.capture_launch(step_graph)
                else:
                    mjw.step(warp_model, warp_data)
            if fused_graph is not None:
                wp.capture_launch(fused_graph)
            elif render_graph is not None:
                wp.capture_launch(render_graph)
            else:
                _render_eager(renderer)
        if sync and device.is_cuda:
            wp.synchronize_device(device)
    return _outputs_dict(renderer)


def destroy_renderer(renderer: dict[str, object]) -> None:
    """Release backend-owned native resources (required for ``ovrtx``)."""
    if renderer.get("backend") == "ovrtx":
        from mjrender.ovrtx_engine import destroy_ovrtx_renderer

        destroy_ovrtx_renderer(renderer)
    for key in (
        "step_graph",
        "render_graph",
        "step_and_render_graph",
        "render_context",
        "rgb",
        "depth",
        "seg",
        "rgb_host",
    ):
        if key in renderer:
            renderer[key] = None


def to_dlpack(array: wp.array):
    """Export a GPU Warp array as a zero-copy DLPack capsule (PyTorch / JAX / CuPy)."""
    return wp.to_dlpack(array)


def read_host(renderer: dict[str, object]) -> dict[str, np.ndarray]:
    """Explicitly copy rendered GPU buffers to NumPy on host (lazily allocates pinned memory)."""
    out: dict[str, np.ndarray] = {}
    if renderer["render_rgb"]:
        if renderer["rgb_host"] is None:
            renderer["rgb_host"] = rgb_host_buffer(renderer["rgb"])
        out["rgb"] = read_rgb(renderer["rgb"], renderer["rgb_host"]).copy()
    if renderer["render_depth"]:
        out["depth"] = renderer["depth"].numpy()
    if renderer["render_seg"]:
        out["seg"] = renderer["seg"].numpy()
    return out
