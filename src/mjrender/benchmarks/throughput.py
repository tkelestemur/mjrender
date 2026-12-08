"""Maximize and compare steady-state renderer throughput on a remote GPU host.

The public entry point runs from macOS and coordinates workers on an SSH host. Internal
worker modes deliberately keep heavyweight renderer imports out of the parent process so
GPU selection environment variables are applied before EGL, CUDA, Warp, or ovrtx are
initialized.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import multiprocessing
import os
import platform
import queue as queue_module
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

from mjrender.defaults import DEFAULT_RENDER_HOST
from mjrender.registry import backend_names
from mjrender.remote import ssh_command, validate_ssh_host

ROOT = Path.cwd().resolve()
REMOTE_ROOT = ".cache/mjrender"
OPTIX_REMOTE_ROOT = ".cache/mjrender_warp_optix"
OVRTX_REMOTE_ROOT = "code/mjrender_ovrtx"
THROUGHPUT_MODULE = "mjrender.benchmarks.throughput"
RESULT_MAGIC = "MJRENDER_FPS_RESULT="
BACKENDS = backend_names()


def _write_text_atomic(path: Path, value: str) -> Path:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(value)
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()
    return path


def _validated_benchmark_destination(destination: Path) -> Path:
    """Restrict destructive bundle refreshes to the benchmark build directory."""
    build_root = (ROOT / "build").resolve()
    resolved = destination.expanduser().resolve()
    if (
        resolved == build_root
        or not resolved.is_relative_to(build_root)
        or not resolved.name.startswith("fps_benchmark")
    ):
        raise ValueError(
            "Benchmark bundle destination must be a named fps_benchmark* directory "
            f"beneath {build_root}, got {resolved}"
        )
    return resolved


def _parse_positive_ints(value: str) -> list[int]:
    values = []
    for token in value.split(","):
        number = int(token.strip())
        if number < 1:
            raise argparse.ArgumentTypeError("values must be positive integers")
        if number not in values:
            values.append(number)
    if not values:
        raise argparse.ArgumentTypeError("at least one value is required")
    return values


def _parse_gpus(value: str) -> list[int]:
    values = _parse_positive_ints(
        ",".join(str(int(token.strip()) + 1) for token in value.split(","))
    )
    return [value - 1 for value in values]


def _emit_result(result: dict[str, object]) -> None:
    print(RESULT_MAGIC + json.dumps(result, sort_keys=True), flush=True)


def _extract_result(output: str) -> dict[str, object]:
    for line in reversed(output.splitlines()):
        if line.startswith(RESULT_MAGIC):
            return json.loads(line[len(RESULT_MAGIC) :])
    raise RuntimeError(f"Remote worker returned no result marker:\n{output[-8000:]}")


def _remote_uv_command(arguments: list[str], *, optix: bool = False) -> str:
    command = [
        ".venv/bin/python",
        "-m",
        THROUGHPUT_MODULE,
        *arguments,
    ]
    root = OPTIX_REMOTE_ROOT if optix else REMOTE_ROOT
    return f'cd "$HOME/{root}" && PYTHONPATH="$PWD/source/src" {shlex.join(command)}'


def _remote_ovrtx_command(arguments: list[str]) -> str:
    command = [".venv/bin/python", "-m", THROUGHPUT_MODULE, *arguments]
    return f'cd "$HOME/{OVRTX_REMOTE_ROOT}" && PYTHONPATH="$PWD/source" {shlex.join(command)}'


def _remote_result(host: str, command: str, timeout: float | None = None) -> dict[str, object]:
    completed = subprocess.run(
        ssh_command(host, command),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    combined = completed.stdout + "\n" + completed.stderr
    if completed.returncode != 0:
        raise RuntimeError(
            f"Remote command failed with exit {completed.returncode}:\n{combined[-12000:]}"
        )
    return _extract_result(combined)


def setup_remote(host: str, *, include_optix: bool = True) -> dict[str, object]:
    from mjrender.backends import mujoco_warp, mujoco_warp_optix, ovrtx

    host = validate_ssh_host(host)
    warp_result = mujoco_warp.setup_remote(host, force=True)
    ovrtx_result = ovrtx.setup_remote(host)
    return {
        "warp_project": warp_result,
        **({"warp-optix": mujoco_warp_optix.setup_remote(host)} if include_optix else {}),
        "ovrtx": ovrtx_result,
    }


def _hardware_info() -> dict[str, object]:
    gpu_query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    gpus = []
    for line in gpu_query.stdout.splitlines():
        index, name, driver, memory, capability = [part.strip() for part in line.split(",")]
        gpus.append(
            {
                "index": int(index),
                "name": name,
                "driver": driver,
                "memory_mib": int(memory),
                "compute_capability": capability,
            }
        )
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "gpus": gpus,
    }


def _opengl_process(
    worker_index: int,
    gpu: int,
    width: int,
    height: int,
    frames: int,
    warmup: int,
    fps: int,
    start_event,
    queue,
) -> None:
    try:
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        import numpy as np

        from mjrender.backends import mujoco_opengl as backend

        context = backend.create_renderer(width, height)
        try:
            last = None
            for index in range(warmup):
                last = backend.render_context_frame(context, index / fps)
            queue.put({"ready": True, "worker": worker_index, "gpu": gpu})
            if not start_event.wait(timeout=600):
                raise TimeoutError("OpenGL start barrier timed out")
            started = time.perf_counter()
            for index in range(frames):
                last = backend.render_context_frame(context, index / fps)
            seconds = time.perf_counter() - started
            queue.put(
                {
                    "worker": worker_index,
                    "gpu": gpu,
                    "seconds": seconds,
                    "checksum": int(np.asarray(last[0, 0], dtype=np.uint64).sum()),
                }
            )
        finally:
            backend.close_renderer(context)
    except BaseException as exc:
        queue.put(
            {
                "worker": worker_index,
                "gpu": gpu,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )


def _collect_ready(processes, queue, expected: int, label: str) -> None:
    ready = 0
    deadline = time.monotonic() + 900
    while ready < expected:
        timeout = max(0.1, min(10.0, deadline - time.monotonic()))
        if deadline <= time.monotonic():
            raise TimeoutError(f"{label} workers did not reach the warmup barrier")
        try:
            message = queue.get(timeout=timeout)
        except queue_module.Empty:
            failed = [process.pid for process in processes if process.exitcode not in (None, 0)]
            if failed:
                raise RuntimeError(
                    f"{label} workers exited during initialization: {failed}"
                ) from None
            continue
        if message.get("error"):
            raise RuntimeError(message.get("traceback") or message["error"])
        if message.get("ready"):
            ready += 1
    failed = [process.pid for process in processes if process.exitcode not in (None, 0)]
    if failed:
        raise RuntimeError(f"{label} workers exited during initialization: {failed}")


def _finish_process_trial(processes, queue, expected: int, label: str) -> list[dict[str, object]]:
    results = []
    deadline = time.monotonic() + 1800
    while len(results) < expected:
        if deadline <= time.monotonic():
            raise TimeoutError(f"{label} workers did not complete")
        try:
            message = queue.get(timeout=min(10.0, max(0.1, deadline - time.monotonic())))
        except queue_module.Empty:
            failed = [process.pid for process in processes if process.exitcode not in (None, 0)]
            if failed:
                raise RuntimeError(
                    f"{label} workers exited before returning results: {failed}"
                ) from None
            continue
        if message.get("error"):
            raise RuntimeError(message.get("traceback") or message["error"])
        if not message.get("ready"):
            results.append(message)
    for process in processes:
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.exitcode != 0:
            raise RuntimeError(f"{label} worker {process.pid} exited with {process.exitcode}")
    return results


def _opengl_trial(
    workers: int,
    gpus: list[int],
    width: int,
    height: int,
    frames: int,
    warmup: int,
    fps: int,
) -> dict[str, object]:
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    queue = context.Queue()
    processes = []
    for worker_index in range(workers):
        gpu = gpus[worker_index % len(gpus)]
        process = context.Process(
            target=_opengl_process,
            args=(
                worker_index,
                gpu,
                width,
                height,
                frames,
                warmup,
                fps,
                start_event,
                queue,
            ),
        )
        process.start()
        processes.append(process)
    try:
        _collect_ready(processes, queue, workers, "OpenGL")
        started = time.perf_counter()
        start_event.set()
        results = _finish_process_trial(processes, queue, workers, "OpenGL")
        wall_seconds = time.perf_counter() - started
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    total_frames = workers * frames
    return {
        "workers": workers,
        "gpus_used": sorted({int(result["gpu"]) for result in results}),
        "frames_per_worker": frames,
        "total_frames": total_frames,
        "wall_seconds": wall_seconds,
        "render_fps": total_frames / max(wall_seconds, 1e-9),
        "rgb_fps": total_frames / max(wall_seconds, 1e-9),
        "throughput_fps": total_frames / max(wall_seconds, 1e-9),
        "worker_seconds": [result["seconds"] for result in results],
        "checksums": [result["checksum"] for result in results],
    }


def _create_warp_context(width: int, height: int, batch: int, ray_backend: str = "warp"):
    import mujoco
    import mujoco_warp as mjw
    import numpy as np
    import warp as wp

    from mjrender.backends.mujoco_warp import _check_ray_backend, _ray_backend_options
    from mjrender.scene import create_model_and_data

    wp.init()
    wp.set_device("cuda:0")
    backend_options = _ray_backend_options(ray_backend)
    model, host_data = create_model_and_data(width=width, height=height)
    warp_model = mjw.put_model(model)
    floor_material_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "floor_material")
    if floor_material_id >= 0:
        repeats = warp_model.mat_texrepeat.numpy()
        repeats[:, floor_material_id] *= 0.5
        warp_model.mat_texrepeat.assign(repeats)
    warp_data = mjw.put_data(model, host_data, nworld=batch)
    render_context = mjw.create_render_context(
        model,
        nworld=batch,
        cam_res=(width, height),
        render_rgb=True,
        render_depth=False,
        render_seg=False,
        use_textures=True,
        use_shadows=True,
        use_ambient_lighting=True,
        enabled_geom_groups=[0, 1, 2],
        render_skybox=True,
        enable_backface_culling=True,
        enable_specular=True,
        enable_emission=True,
        enable_per_light_ambient=True,
        **backend_options,
    )
    _check_ray_backend(render_context, ray_backend)
    return {
        "model": model,
        "host_data": host_data,
        "warp_model": warp_model,
        "warp_data": warp_data,
        "render_context": render_context,
        "rgb": wp.empty((batch, height, width, 3), dtype=wp.uint8),
        "batch": batch,
        "np": np,
        "mjw": mjw,
        "wp": wp,
    }


def _warp_render(context: dict[str, object], time_s: float) -> None:
    from mjrender.backends.mujoco_warp import WARP_EXPOSURE_SCALE
    from mjrender.pixels import packed_rgb
    from mjrender.scene import set_scene_time

    np = context["np"]
    mjw = context["mjw"]
    model = context["model"]
    host_data = context["host_data"]
    warp_data = context["warp_data"]
    batch = context["batch"]
    set_scene_time(model, host_data, time_s)
    warp_data.geom_xpos.assign(np.repeat(host_data.geom_xpos[None], batch, axis=0))
    if hasattr(warp_data, "geom_xquat"):
        warp_data.geom_xquat.assign(np.repeat(host_data.geom_xquat[None], batch, axis=0))
    else:
        warp_data.geom_xmat.assign(
            np.repeat(host_data.geom_xmat.reshape(1, model.ngeom, 3, 3), batch, axis=0)
        )
    warp_data.cam_xpos.assign(np.repeat(host_data.cam_xpos[None], batch, axis=0))
    warp_data.cam_xmat.assign(
        np.repeat(host_data.cam_xmat.reshape(1, model.ncam, 3, 3), batch, axis=0)
    )
    mjw.refit_bvh(context["warp_model"], warp_data, context["render_context"])
    mjw.render(context["warp_model"], warp_data, context["render_context"])
    rc = context["render_context"]
    rgb = context["rgb"]
    context["wp"].launch(
        packed_rgb,
        dim=rgb.shape[:3],
        inputs=[rc.rgb_data, rc.rgb_adr, 0, rgb.shape[2], 1, WARP_EXPOSURE_SCALE],
        outputs=[rgb],
        device=rgb.device,
    )
    context["wp"].synchronize()


def _warp_readback(context: dict[str, object]) -> int:
    np = context["np"]
    pixels = context["rgb"].numpy()
    return int(pixels[:, 0, 0].astype(np.uint64).sum() % (2**32))


def _warp_process(
    gpu: int,
    width: int,
    height: int,
    batch: int,
    steps: int,
    warmup: int,
    fps: int,
    start_event,
    queue,
    ray_backend: str = "warp",
) -> None:
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        context = _create_warp_context(width, height, batch, ray_backend)
        for index in range(warmup):
            _warp_render(context, index / fps)
            _warp_readback(context)
        queue.put({"ready": True, "gpu": gpu})
        if not start_event.wait(timeout=600):
            raise TimeoutError("Warp start barrier timed out")
        render_seconds = 0.0
        rgb_seconds = 0.0
        checksum = 0
        for index in range(steps):
            started = time.perf_counter()
            _warp_render(context, index / fps)
            render_seconds += time.perf_counter() - started
            started = time.perf_counter()
            checksum ^= _warp_readback(context)
            rgb_seconds += time.perf_counter() - started
        queue.put(
            {
                "gpu": gpu,
                "render_seconds": render_seconds,
                "rgb_seconds": rgb_seconds,
                "checksum": checksum,
            }
        )
    except BaseException as exc:
        queue.put(
            {
                "gpu": gpu,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )


def _warp_trial(
    batch: int,
    gpus: list[int],
    width: int,
    height: int,
    steps: int,
    warmup: int,
    fps: int,
    ray_backend: str = "warp",
) -> dict[str, object]:
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    queue = context.Queue()
    processes = []
    for gpu in gpus:
        process = context.Process(
            target=_warp_process,
            args=(gpu, width, height, batch, steps, warmup, fps, start_event, queue, ray_backend),
        )
        process.start()
        processes.append(process)
    try:
        _collect_ready(processes, queue, len(processes), "Warp")
        start_event.set()
        results = _finish_process_trial(processes, queue, len(processes), "Warp")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    frames = batch * steps * len(gpus)
    render_seconds = max(float(result["render_seconds"]) for result in results)
    rgb_seconds = max(float(result["rgb_seconds"]) for result in results)
    total_seconds = max(
        float(result["render_seconds"]) + float(result["rgb_seconds"]) for result in results
    )
    return {
        "batch_per_gpu": batch,
        "ray_backend": ray_backend,
        "gpu_processes": len(gpus),
        "total_environments": batch * len(gpus),
        "steps": steps,
        "total_frames": frames,
        "render_seconds": render_seconds,
        "rgb_seconds": rgb_seconds,
        "render_fps": frames / max(render_seconds, 1e-9),
        "rgb_fps": frames / max(total_seconds, 1e-9),
        "throughput_fps": frames / max(total_seconds, 1e-9),
        "checksums": [result["checksum"] for result in results],
        "gpus_used": gpus,
    }


def _write_ovrtx_multi_env_stage(bundle_path: Path, environments: int) -> tuple[Path, str]:
    bundle = json.loads(bundle_path.read_text())
    columns = math.ceil(math.sqrt(environments))
    rows = math.ceil(environments / columns)
    if columns * rows != environments:
        raise ValueError("ovrtx batch sizes must form a complete rectangular tile grid")
    references = []
    cameras = []
    for index in range(environments):
        name = f"Environment_{index:04d}"
        references.append(
            f'''    def Xform "{name}" (
        prepend references = @./{bundle["scene"]}@
    ) {{
        double3 xformOp:translate = ({index * 1000}, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}'''
        )
        cameras.append(f"</World/{name}/Camera>")
    camera_targets = ",\n        ".join(cameras)
    output_width = int(bundle["width"]) * columns
    output_height = int(bundle["height"]) * rows
    stage = f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
    startTimeCode = 1
    endTimeCode = {bundle["frames"]}
    timeCodesPerSecond = {bundle["fps"]}
)

def Xform "World" {{
{chr(10).join(references)}
}}

def Scope "Render" {{
    def RenderProduct "MultiEnvironment" {{
        int2 resolution = ({output_width}, {output_height})
        rel camera = [
        {camera_targets}
        ]
        rel orderedVars = [<LdrColor>]
        token omni:rtx:background:source:type = "domeLight"
        token omni:rtx:rendermode = "PathTracing"
        token[] omni:rtx:waitForEvents = ["AllLoadingFinished", "OnlyOnFirstRequest"]
        int omni:rtx:pt:samplesPerPixel = {bundle["samples"]}
        int omni:rtx:pt:samplesPerIteration = 4
        bool omni:rtx:pt:adaptiveSampling:enabled = true
        bool omni:rtx:pt:denoising:enabled = true
        bool omni:rtx:pt:denoising:optix:temporal = false
        int omni:rtx:pt:limits:maxBounces = 12
        int omni:rtx:pt:limits:extraSpecularAndTransmissiveBounces = 0
        uint[] deviceIds = [0]
        def RenderVar "LdrColor" {{
            string sourceName = "LdrColor"
        }}
    }}
}}
"""
    stage_path = bundle_path.parent / f"multi_environment_{environments}.usda"
    stage_path.write_text(stage)
    return stage_path, "/Render/MultiEnvironment"


def _map_ovrtx_product(product, render_product: str) -> tuple[list[list[int]], int]:
    import numpy as np

    from mjrender.backends.ovrtx import _map_rgb

    shapes = []
    checksum = 0
    for frame in product.frames:
        copied = _map_rgb(frame, f"{render_product}/LdrColor")
        shapes.append(list(copied.shape))
        checksum ^= int(copied[0, 0].astype(np.uint64).sum())
    return shapes, checksum


def _ovrtx_process(
    bundle_path: Path,
    environments: int,
    stage_path: Path,
    render_product: str,
    gpu: int,
    steps: int,
    warmup: int,
    start_event,
    queue,
) -> None:
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        import ovrtx

        bundle = json.loads(bundle_path.read_text())
        log_path = bundle_path.parent / f"ovrtx_{environments}_gpu_{gpu}.log"
        renderer = ovrtx.Renderer(
            ovrtx.RendererConfig(
                log_level="warn",
                log_file_path=str(log_path),
                active_cuda_gpus="0",
                keep_system_alive=True,
            )
        )
        renderer.open_usd(str(stage_path))
        shapes = []
        checksum = 0
        for index in range(warmup):
            renderer.update_from_usd_time((index % bundle["frames"] + 1) / bundle["fps"])
            products = renderer.step(render_products={render_product}, delta_time=1 / bundle["fps"])
            shapes, value = _map_ovrtx_product(products[render_product], render_product)
            checksum ^= value
        queue.put({"ready": True, "gpu": gpu})
        if not start_event.wait(timeout=1200):
            raise TimeoutError("ovrtx start barrier timed out")
        render_seconds = 0.0
        rgb_seconds = 0.0
        for index in range(steps):
            renderer.update_from_usd_time((index % bundle["frames"] + 1) / bundle["fps"])
            started = time.perf_counter()
            products = renderer.step(render_products={render_product}, delta_time=1 / bundle["fps"])
            render_seconds += time.perf_counter() - started
            started = time.perf_counter()
            shapes, value = _map_ovrtx_product(products[render_product], render_product)
            rgb_seconds += time.perf_counter() - started
            checksum ^= value
        expected_pixels = environments * int(bundle["width"]) * int(bundle["height"])
        actual_pixels = sum(shape[0] * shape[1] for shape in shapes)
        if actual_pixels != expected_pixels:
            raise RuntimeError(
                f"ovrtx tiled output has {actual_pixels} pixels; expected {expected_pixels} "
                f"for {environments} full-resolution environments (shapes={shapes})"
            )
        del renderer
        queue.put(
            {
                "gpu": gpu,
                "render_seconds": render_seconds,
                "readback_seconds": rgb_seconds,
                "output_shapes": shapes,
                "checksum": checksum,
            }
        )
    except BaseException as exc:
        queue.put(
            {
                "gpu": gpu,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )


def _ovrtx_trial(
    bundle_path: Path,
    environments: int,
    gpus: list[int],
    steps: int,
    warmup: int,
) -> dict[str, object]:
    stage_path, render_product = _write_ovrtx_multi_env_stage(bundle_path, environments)
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    queue = context.Queue()
    processes = []
    for gpu in gpus:
        process = context.Process(
            target=_ovrtx_process,
            args=(
                bundle_path,
                environments,
                stage_path,
                render_product,
                gpu,
                steps,
                warmup,
                start_event,
                queue,
            ),
        )
        process.start()
        processes.append(process)
    try:
        _collect_ready(processes, queue, len(processes), "ovrtx")
        start_event.set()
        results = _finish_process_trial(processes, queue, len(processes), "ovrtx")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
    render_seconds = max(float(result["render_seconds"]) for result in results)
    total_seconds = max(
        float(result["render_seconds"]) + float(result["readback_seconds"]) for result in results
    )
    readback_seconds = max(float(result["readback_seconds"]) for result in results)
    total_frames = environments * steps * len(gpus)
    return {
        "batch_per_gpu": environments,
        "gpu_processes": len(gpus),
        "total_environments": environments * len(gpus),
        "gpus_used": gpus,
        "steps": steps,
        "total_frames": total_frames,
        "render_seconds": render_seconds,
        "readback_seconds": readback_seconds,
        "render_fps": total_frames / max(render_seconds, 1e-9),
        "rgb_fps": total_frames / max(total_seconds, 1e-9),
        "throughput_fps": total_frames / max(total_seconds, 1e-9),
        "output_shapes": [result["output_shapes"] for result in results],
        "checksums": [result["checksum"] for result in results],
    }


def _prepare_bundles(
    destination: Path,
    frames: int,
    width: int,
    height: int,
    fps: int,
    samples: int,
) -> dict[str, object]:
    from mjrender.backends.ovrtx import prepare_ovrtx_bundle

    destination = _validated_benchmark_destination(destination)
    shutil.rmtree(destination, ignore_errors=True)
    ovrtx_dir = destination / "ovrtx"
    times = [index / fps for index in range(max(1, frames))]
    ovrtx_bundle = prepare_ovrtx_bundle(
        ovrtx_dir, times, width, height, fps, samples, "PathTracing"
    )
    return {
        "destination": str(destination),
        "ovrtx_bundle": str(ovrtx_bundle),
    }


def _trial_arguments(args, gpus: list[int]) -> list[str]:
    return [
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--frames",
        str(args.frames),
        "--warmup",
        str(args.warmup),
        "--fps",
        str(args.fps),
        "--gpus",
        ",".join(map(str, gpus)),
    ]


def _best_trial(trials: list[dict[str, object]]) -> dict[str, object] | None:
    successful = [
        trial
        for trial in trials
        if "error" not in trial and trial.get("throughput_fps", trial.get("render_fps"))
    ]
    return (
        max(
            successful,
            key=lambda trial: float(trial.get("throughput_fps", trial["render_fps"])),
        )
        if successful
        else None
    )


def _run_trials(values, function) -> list[dict[str, object]]:
    trials = []
    for value in values:
        try:
            trials.append(function(value))
        except Exception as exc:
            trials.append({"configuration": value, "error": f"{type(exc).__name__}: {exc}"})
    return trials


def run_suite(args: argparse.Namespace) -> dict[str, object]:
    args.host = validate_ssh_host(args.host)
    setup = (
        setup_remote(args.host, include_optix="warp-optix" in args.backends)
        if not args.no_setup
        else None
    )
    hardware = _remote_result(args.host, _remote_uv_command(["__hardware"]))
    available_gpus = [int(gpu["index"]) for gpu in hardware["gpus"]]
    gpus = args.gpus if args.gpus is not None else available_gpus
    missing = sorted(set(gpus) - set(available_gpus))
    if missing:
        raise ValueError(f"Requested GPU indices are unavailable on {args.host}: {missing}")
    prepared = None
    if "ovrtx" in args.backends:
        prepared = _remote_result(
            args.host,
            _remote_uv_command(
                [
                    "__prepare",
                    "--destination",
                    "build/fps_benchmark",
                    "--frames",
                    str(args.frames),
                    "--width",
                    str(args.width),
                    "--height",
                    str(args.height),
                    "--fps",
                    str(args.fps),
                    "--samples",
                    str(args.samples),
                ]
            ),
            timeout=300,
        )
    common = _trial_arguments(args, gpus)
    results = {}
    if "opengl" in args.backends:
        trials = _run_trials(
            args.opengl_workers,
            lambda workers: _remote_result(
                args.host,
                _remote_uv_command(["__opengl", "--workers", str(workers), *common]),
                timeout=1800,
            ),
        )
        results["opengl"] = {
            "strategy": "independent EGL contexts distributed across GPUs",
            "trials": trials,
            "best": _best_trial(trials),
        }
    for backend in ("warp", "warp-optix"):
        if backend not in args.backends:
            continue
        ray_backend = "optix" if backend == "warp-optix" else "warp"
        trials = _run_trials(
            args.warp_batches,
            lambda batch, ray_backend=ray_backend: _remote_result(
                args.host,
                _remote_uv_command(
                    ["__warp", "--ray-backend", ray_backend, "--batch", str(batch), *common],
                    optix=ray_backend == "optix",
                ),
                timeout=1800,
            ),
        )
        results[backend] = {
            "strategy": "one batched nworld renderer per GPU",
            "trials": trials,
            "best": _best_trial(trials),
        }
    if "ovrtx" in args.backends:
        assert prepared is not None
        trials = _run_trials(
            args.ovrtx_batches,
            lambda environments: _remote_result(
                args.host,
                _remote_ovrtx_command(
                    [
                        "__ovrtx",
                        "--bundle",
                        prepared["ovrtx_bundle"],
                        "--environments",
                        str(environments),
                        "--steps",
                        str(args.frames),
                        "--warmup",
                        str(args.warmup),
                        "--gpus",
                        ",".join(map(str, gpus)),
                    ]
                ),
                timeout=3600,
            ),
        )
        results["ovrtx"] = {
            "strategy": "one full-resolution tiled multi-camera process per GPU",
            "trials": trials,
            "best": _best_trial(trials),
        }
    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "host": args.host,
        "hardware": hardware,
        "configuration": {
            "scene": "fr3_renderer_evaluation",
            "width": args.width,
            "height": args.height,
            "fps_trajectory": args.fps,
            "timed_steps_or_frames": args.frames,
            "warmup": args.warmup,
            "path_tracing_samples": args.samples,
            "gpus": gpus,
            "encoding_included": False,
        },
        "methodology": (
            "Steady-state rendering of the canonical moving FR3 scene. Initialization, shader "
            "compilation, warmup, video encoding, and SSH transfer are excluded. "
            "throughput_fps is the comparable completed-image metric; render_fps measures the "
            "renderer call and may exclude an asynchronous GPU-to-host mapping step."
        ),
        "setup": setup,
        "results": results,
    }


def _format_number(value: object) -> str:
    if value is None:
        return "—"
    return f"{float(value):,.2f}"


def _trial_label(backend: str, trial: dict[str, object]) -> str:
    if backend in ("warp", "warp-optix"):
        return f"batch {trial['batch_per_gpu']} × {trial['gpu_processes']} GPUs"
    if backend == "ovrtx":
        return f"tile {trial['batch_per_gpu']} × {trial['gpu_processes']} GPU processes"
    noun = "process" if int(trial["workers"]) == 1 else "processes"
    return f"{trial['workers']} {noun}"


def format_markdown(result: dict[str, object]) -> str:
    config = result["configuration"]
    hardware = result["hardware"]
    lines = [
        "# Renderer throughput benchmark",
        "",
        f"Generated: {result['generated_at']}",
        "",
        "## Test configuration",
        "",
        f"- Host: `{result['host']}` (`{hardware['hostname']}`)",
        f"- CPU: {hardware['logical_cpus']} logical CPUs, {hardware['architecture']}",
        f"- GPUs: {len(hardware['gpus'])} × {hardware['gpus'][0]['name']}",
        f"- Resolution: {config['width']}×{config['height']} per environment",
        f"- Scene: `{config['scene']}` with the shared robot and multi-view camera trajectory",
        f"- Path tracer (`ovrtx`): {config['path_tracing_samples']} samples per pixel",
        f"- Warmup: {config['warmup']} frames; timed work: "
        f"{config['timed_steps_or_frames']} frames/steps",
        "- Video encoding, initialization, shader compilation, and SSH transfer are excluded.",
        "",
        "`throughput_fps` is the primary comparison: it measures completed images available "
        "through each backend's normal result API. For Warp, Warp + OptiX, and ovrtx this "
        "includes GPU-to-host RGB transfer; OpenGL always returns host pixels. `render_fps` "
        "is also shown, but can exclude asynchronous result mapping. `readback_fps` isolates "
        "GPU-to-host conversion where the backend reports it.",
        "",
        "## Best measured throughput",
        "",
        "| Rank | Backend | Best configuration | Throughput FPS | Render-call FPS |",
        "| ---: | --- | --- | ---: | ---: |",
    ]
    ranking = []
    for backend, details in result["results"].items():
        if details.get("best"):
            ranking.append((backend, details))
    ranking.sort(
        key=lambda item: float(
            item[1]["best"].get("throughput_fps", item[1]["best"]["render_fps"])
        ),
        reverse=True,
    )
    for rank, (backend, details) in enumerate(ranking, start=1):
        best = details["best"]
        lines.append(
            f"| {rank} | {backend} | {_trial_label(backend, best)} | "
            f"{_format_number(best.get('throughput_fps', best['render_fps']))} | "
            f"{_format_number(best['render_fps'])} |"
        )
    if result.get("findings"):
        lines.extend(["", "## Findings", ""])
        lines.extend(f"- {finding}" for finding in result["findings"])
    for backend, details in result["results"].items():
        lines.extend(
            [
                "",
                f"## {backend} scaling",
                "",
                f"Strategy: {details['strategy']}.",
                "",
                "| Configuration | Environments/workers | Throughput FPS | Render-call FPS "
                "| Readback FPS | Host RGB FPS | Notes |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for trial in details["trials"]:
            if "error" in trial:
                lines.append(
                    f"| {trial.get('configuration', 'unknown')} | — | — | — | — | — | "
                    f"{trial['error']} |"
                )
                continue
            name = _trial_label(backend, trial)
            if backend in {"warp", "warp-optix", "ovrtx"}:
                count = trial["total_environments"]
            else:
                count = trial["workers"]
            notes = f"GPUs {trial.get('gpus_used', [])}"
            lines.append(
                f"| {name} | {count} | "
                f"{_format_number(trial.get('throughput_fps', trial['render_fps']))} | "
                f"{_format_number(trial['render_fps'])} | "
                f"{_format_number(trial.get('readback_fps'))} | "
                f"{_format_number(trial.get('rgb_fps'))} | {notes} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Use the peak of each scaling curve for aggregate dataset-generation throughput. "
            "Use the single-worker or single-environment row for latency-sensitive interactive "
            "rendering. These figures compare the configured pipelines, not equal perceptual "
            "quality: OpenGL, Warp, and Warp + OptiX use their native raster/ray settings, "
            "while ovrtx uses the stated path-tracing sample count.",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scale and compare renderer FPS on a remote multi-GPU host."
    )
    parser.add_argument("--host", default=DEFAULT_RENDER_HOST)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30, help="Analytical trajectory sampling rate")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--gpus", type=_parse_gpus)
    parser.add_argument(
        "--opengl-workers",
        type=_parse_positive_ints,
        default=[1, 2, 4, 8, 16, 32, 64, 128],
    )
    parser.add_argument(
        "--warp-batches",
        type=_parse_positive_ints,
        default=[1, 4, 16, 64, 128, 256],
        help="Batch sizes per GPU for both Warp and warp-optix",
    )
    parser.add_argument("--ovrtx-batches", type=_parse_positive_ints, default=[1, 4, 16])
    parser.add_argument("--no-setup", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs/fps_benchmark.json"))
    parser.add_argument("--report", type=Path, default=Path("outputs/fps_benchmark.md"))
    return parser


def _internal_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--gpus", type=_parse_gpus, default=[0])
    return parser


def _run_internal(arguments: list[str]) -> int:
    mode = arguments[0]
    if mode == "__hardware":
        _emit_result(_hardware_info())
        return 0
    if mode == "__prepare":
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--destination", type=Path, required=True)
        parser.add_argument("--frames", type=int, required=True)
        parser.add_argument("--width", type=int, required=True)
        parser.add_argument("--height", type=int, required=True)
        parser.add_argument("--fps", type=int, required=True)
        parser.add_argument("--samples", type=int, required=True)
        args = parser.parse_args(arguments[1:])
        _emit_result(
            _prepare_bundles(
                args.destination.resolve(),
                args.frames,
                args.width,
                args.height,
                args.fps,
                args.samples,
            )
        )
        return 0
    if mode == "__ovrtx":
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--bundle", type=Path, required=True)
        parser.add_argument("--environments", type=int, required=True)
        parser.add_argument("--steps", type=int, required=True)
        parser.add_argument("--warmup", type=int, required=True)
        parser.add_argument("--gpus", type=_parse_gpus, required=True)
        args = parser.parse_args(arguments[1:])
        _emit_result(
            _ovrtx_trial(
                args.bundle.expanduser().resolve(),
                args.environments,
                args.gpus,
                args.steps,
                args.warmup,
            )
        )
        return 0
    parser = _internal_parser()
    if mode == "__opengl":
        parser.add_argument("--workers", type=int, required=True)
        args = parser.parse_args(arguments[1:])
        _emit_result(
            _opengl_trial(
                args.workers,
                args.gpus,
                args.width,
                args.height,
                args.frames,
                args.warmup,
                args.fps,
            )
        )
        return 0
    if mode == "__warp":
        parser.add_argument("--batch", type=int, required=True)
        parser.add_argument("--ray-backend", choices=["warp", "optix"], default="warp")
        args = parser.parse_args(arguments[1:])
        _emit_result(
            _warp_trial(
                args.batch,
                args.gpus,
                args.width,
                args.height,
                args.frames,
                args.warmup,
                args.fps,
                ray_backend=args.ray_backend,
            )
        )
        return 0
    raise ValueError(f"Unknown internal mode: {mode}")


def main(argv: list[str] | None = None) -> int:
    if argv is None and "--" in sys.argv:
        arguments = list(sys.argv[sys.argv.index("--") + 1 :])
    else:
        arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        if arguments and arguments[0].startswith("__"):
            return _run_internal(arguments)
        args = build_parser().parse_args(arguments)
        result = run_suite(args)
        output = args.output.expanduser().resolve()
        report = args.report.expanduser().resolve()
        _write_text_atomic(output, json.dumps(result, indent=2, sort_keys=True) + "\n")
        _write_text_atomic(report, format_markdown(result))
        print(format_markdown(result))
        print(f"\nJSON: {output}\nReport: {report}")
        return 0
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        traceback.print_exc()
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
