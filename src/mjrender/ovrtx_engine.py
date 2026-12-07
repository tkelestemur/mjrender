"""Zero-copy, batched GPU mujoco_warp -> ovstage -> ovrtx renderer integration.

Uses USD ``PointInstancer`` prototypes (one static instancer, one dynamic instancer)
with a shared floor, sky dome, and directional key light, plus GPU-resident CUDA
``ovstage`` writes and tiled ``LdrColor`` GPU untiling.
"""

from __future__ import annotations

import contextlib
import math
import tempfile
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

from mjrender.backends.ovrtx import (
    OVRTX_DOME_INTENSITY,
    _format_matrix,
    _format_number,
    _lights_usda,
    _load_sdf,
    _matrix,
    _normalize_render_mode,
    _usd_identifier,
    _write_floor_checker,
    _write_gradient_sky,
    _write_material,
    _write_mesh,
)
from mjrender.geometry import box_mesh, capsule_mesh, cylinder_mesh, sphere_mesh
from mjrender.pixels import pack_point_instancer_poses, untile_rgba_to_rgb
from mjrender.scene_bundle import _extract_lights, material_for_geom


def _tile_grid(nworld: int) -> tuple[int, int]:
    """Choose a compact rectangular tile grid (cols, rows) with cols * rows == nworld."""
    rows = int(math.isqrt(nworld))
    while rows > 1 and nworld % rows != 0:
        rows -= 1
    return nworld // rows, rows


def _model_geom_mesh(model: mujoco.MjModel, geom_id: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return local (vertices, faces, smooth) for a non-plane MuJoCo geom."""
    geom_type = int(model.geom_type[geom_id])
    size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
    if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        verts, faces = box_mesh(size)
        return verts, faces, False
    if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        radius = float(size[0])
        verts, faces = sphere_mesh((radius, radius, radius))
        return verts, faces, True
    if geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        verts, faces = sphere_mesh((float(size[0]), float(size[1]), float(size[2])))
        return verts, faces, True
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        verts, faces = cylinder_mesh(float(size[0]), float(size[1]))
        return verts, faces, True
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        verts, faces = capsule_mesh(float(size[0]), float(size[1]))
        return verts, faces, True
    if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh_id = int(model.geom_dataid[geom_id])
        vadr = int(model.mesh_vertadr[mesh_id])
        vnum = int(model.mesh_vertnum[mesh_id])
        fadr = int(model.mesh_faceadr[mesh_id])
        fnum = int(model.mesh_facenum[mesh_id])
        verts = np.asarray(model.mesh_vert[vadr : vadr + vnum], dtype=np.float32)
        faces = np.asarray(model.mesh_face[fadr : fadr + fnum], dtype=np.int32)
        mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or ""
        return verts, faces, mesh_name != "mesh_gem"
    raise ValueError(f"Unsupported MuJoCo geom type {geom_type} for ovrtx engine")


def _dynamic_body_mask(model: mujoco.MjModel) -> np.ndarray:
    """Mark bodies that can move during physics simulation (non-static descendants of joints)."""
    dynamic = np.zeros(model.nbody, dtype=bool)
    for body_id in range(1, model.nbody):
        parent = int(model.body_parentid[body_id])
        if int(model.body_dofnum[body_id]) > 0 or dynamic[parent]:
            dynamic[body_id] = True
    return dynamic


def _rendermode_attributes_usda(
    render_mode_token: str,
    *,
    use_shadows: bool,
    samples: int,
    denoise: bool,
    max_bounces: int,
) -> str:
    shadows = "true" if use_shadows else "false"
    denoise_str = "true" if denoise else "false"
    if render_mode_token == "MinimalRendering":
        return (
            '        token omni:rtx:rendermode = "MinimalRendering"\n'
            "        int omni:rtx:minimal:mode = 3\n"
            f"        bool omni:rtx:minimal:castShadows = {shadows}\n"
            "        bool omni:rtx:minimal:useMinimalPipeline = true\n"
            "        int omni:rtx:minimal:dlss:mode = 0\n"
            '        token omni:rtx:post:aa:op = "none"\n'
        )
    if render_mode_token == "RealTimePathTracing":
        return (
            '        token omni:rtx:rendermode = "RealTimePathTracing"\n'
            f"        int omni:rtx:rtpt:spp = {max(1, int(samples))}\n"
            f"        uint omni:rtx:rtpt:maxBounces = {max(1, int(max_bounces))}\n"
            "        uint omni:rtx:rtpt:extraSpecularAndTransmissiveBounces = 0\n"
        )
    return (
        '        token omni:rtx:rendermode = "PathTracing"\n'
        f"        int omni:rtx:pt:samplesPerPixel = {max(1, int(samples))}\n"
        f"        int omni:rtx:pt:samplesPerIteration = {min(4, max(1, int(samples)))}\n"
        "        bool omni:rtx:pt:adaptiveSampling:enabled = false\n"
        f"        bool omni:rtx:pt:denoising:enabled = {denoise_str}\n"
        "        bool omni:rtx:pt:denoising:optix:temporal = false\n"
        f"        uint omni:rtx:pt:limits:maxBounces = {max(1, int(max_bounces))}\n"
        "        uint omni:rtx:pt:limits:extraSpecularAndTransmissiveBounces = 0\n"
        '        token omni:rtx:post:aa:op = "none"\n'
    )


def _write_point_instancer(
    stream,
    name: str,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_ids: list[int],
    material_ids: dict[int, str],
    offsets: np.ndarray,
) -> None:
    if not geom_ids:
        return
    nworld = len(offsets)
    proto_paths: list[str] = []
    stream.write(f'    def PointInstancer "{name}" {{\n')
    stream.write('        def Scope "Prototypes" {\n')
    for idx, geom_id in enumerate(geom_ids):
        pname = f"Proto_{idx:03d}"
        verts, faces, smooth = _model_geom_mesh(model, geom_id)
        stream.write(f'            def Xform "{pname}" {{\n')
        _write_mesh(
            stream,
            "Surface",
            verts,
            faces,
            material_ids[geom_id],
            "                ",
            smooth=smooth,
        )
        stream.write("            }\n")
        proto_paths.append(f"</World/{name}/Prototypes/{pname}>")
    stream.write("        }\n")

    n_geoms = len(geom_ids)
    proto_indices = [i for _ in range(nworld) for i in range(n_geoms)]
    base_pos = [np.asarray(data.geom_xpos[gid], dtype=np.float64) for gid in geom_ids]
    base_quats = []
    for gid in geom_ids:
        q = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q, data.geom_xmat[gid])
        base_quats.append(f"({q[0]:.6g}, {q[1]:.6g}, {q[2]:.6g}, {q[3]:.6g})")

    positions = [
        f"({p[0] + off[0]:.6g}, {p[1] + off[1]:.6g}, {p[2] + off[2]:.6g})"
        for off in offsets
        for p in base_pos
    ]
    orientations = base_quats * nworld
    stream.write(f"        rel prototypes = [{', '.join(proto_paths)}]\n")
    stream.write(f"        int[] protoIndices = [{', '.join(map(str, proto_indices))}]\n")
    stream.write(f"        point3f[] positions = [{', '.join(positions)}]\n")
    stream.write(f"        quath[] orientations = [{', '.join(orientations)}]\n")
    stream.write("    }\n")


def build_instanced_stage(
    destination: Path,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    nworld: int,
    width: int,
    height: int,
    camera_id: int,
    render_mode: str = "minimal",
    use_shadows: bool = True,
    samples: int = 1,
    denoise: bool = False,
    max_bounces: int = 1,
    env_spacing: float | None = None,
    enabled_geom_groups: Sequence[int] = (0, 1, 2),
    device_ordinal: int = 0,
) -> dict[str, object]:
    """Export a PointInstancer multi-environment binary OpenUSD stage directly from ``MjModel``."""
    destination.mkdir(parents=True, exist_ok=True)
    _, render_mode_token = _normalize_render_mode(render_mode)
    cols, rows = _tile_grid(nworld)
    group_set = {int(g) for g in enabled_geom_groups}
    if env_spacing is None:
        env_spacing = max(8.0, float(model.stat.extent) * 4.0)

    mujoco.mj_forward(model, data)
    dynamic_bodies = _dynamic_body_mask(model)

    materials: dict[str, dict[str, object]] = {}
    material_ids: dict[int, str] = {}
    static_geom_ids: list[int] = []
    dyn_geom_ids: list[int] = []
    plane_geom_id: int | None = None
    plane_z = -0.012
    for geom_id in range(model.ngeom):
        if int(model.geom_group[geom_id]) not in group_set:
            continue
        desc = material_for_geom(model, geom_id)
        if float(desc["rgba"][3]) <= 0.001:
            continue
        if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            if plane_geom_id is None:
                plane_geom_id = geom_id
                plane_z = float(data.geom_xpos[geom_id][2])
            continue
        ident = _usd_identifier(str(desc["name"]))
        material_ids[geom_id] = ident
        materials.setdefault(ident, desc)
        if dynamic_bodies[int(model.geom_bodyid[geom_id])]:
            dyn_geom_ids.append(geom_id)
        else:
            static_geom_ids.append(geom_id)

    has_plane = plane_geom_id is not None
    floor_material_ident = "floor_checker"
    if has_plane:
        plane_desc = material_for_geom(model, plane_geom_id)
        plane_textures = [t for t in plane_desc.get("textures", ()) if t]
        if any("checker" in str(t).lower() for t in plane_textures):
            floor_checker_path = _write_floor_checker(destination)
            materials["floor_checker"] = {
                "rgba": [1.0, 1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.5,
                "specular": 0.25,
                "diffuse_texture": floor_checker_path.name,
            }
        else:
            floor_material_ident = _usd_identifier(str(plane_desc["name"]))
            materials.setdefault(floor_material_ident, plane_desc)
    sky_path = _write_gradient_sky(destination)

    offsets = np.zeros((nworld, 3), dtype=np.float32)
    for w in range(nworld):
        offsets[w, 0] = (w % cols) * env_spacing
        offsets[w, 1] = (w // cols) * env_spacing

    # Single shared floor spanning the entire environment grid (zero overlapping floor planes).
    half_x = (cols * env_spacing + 60.0) * 0.5
    half_y = (rows * env_spacing + 60.0) * 0.5
    cx = (cols - 1) * env_spacing * 0.5
    cy = (rows - 1) * env_spacing * 0.5
    tile_size = 2.0 / 3.0
    floor_verts = np.array(
        [
            [cx - half_x, cy - half_y, plane_z],
            [cx + half_x, cy - half_y, plane_z],
            [cx + half_x, cy + half_y, plane_z],
            [cx - half_x, cy + half_y, plane_z],
        ],
        dtype=np.float32,
    )
    floor_faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    u0, u1 = (cx - half_x) / tile_size, (cx + half_x) / tile_size
    v0, v1 = (cy - half_y) / tile_size, (cy + half_y) / tile_size
    floor_uvs = np.array(
        [[u0, v0], [u1, v0], [u1, v1], [u0, v0], [u1, v1], [u0, v1]],
        dtype=np.float32,
    )

    all_lights = _extract_lights(model, data)
    shared_lights = [light for light in all_lights if light["type"] == "directional"]
    if not shared_lights and bool(model.vis.headlight.active):
        shared_lights = [
            {
                "name": "headlight_key",
                "type": "directional",
                "position": [0.0, 0.0, 4.0],
                "direction": [-0.35, 0.25, -0.90],
                "diffuse": [float(c) for c in model.vis.headlight.diffuse],
                "intensity": 1.0,
                "cast_shadow": bool(use_shadows),
            }
        ]
    if not use_shadows:
        shared_lights = [{**light, "cast_shadow": False} for light in shared_lights]
    lights_usda = _lights_usda(shared_lights)

    fovy = float(model.cam_fovy[camera_id])
    vertical_aperture = 24.0
    focal_length = 0.5 * vertical_aperture / math.tan(math.radians(fovy) / 2.0)
    horizontal_aperture = vertical_aperture * width / height
    cam_pos = np.asarray(data.cam_xpos[camera_id], dtype=np.float64)
    cam_rot = np.asarray(data.cam_xmat[camera_id], dtype=np.float64).reshape(3, 3)

    rendermode_usda = _rendermode_attributes_usda(
        render_mode_token,
        use_shadows=use_shadows,
        samples=samples,
        denoise=denoise,
        max_bounces=max_bounces,
    )

    stage_usda = destination / "stage.usda"
    with stage_usda.open("w") as stream:
        stream.write(
            '#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n'
            ")\n\n"
            'def Xform "World" {\n    def Scope "Materials" {\n'
        )
        for ident, desc in materials.items():
            _write_material(stream, ident, desc)
        stream.write("    }\n")
        if has_plane:
            _write_mesh(
                stream,
                "SharedFloor",
                floor_verts,
                floor_faces,
                floor_material_ident,
                "    ",
                uvs=floor_uvs,
            )
        if lights_usda:
            stream.write(lights_usda + "\n")
        stream.write(
            '    def DomeLight "StudioDome" (\n'
            '        prepend apiSchemas = ["ShapingAPI"]\n'
            "    ) {\n"
            f"        float inputs:intensity = {_format_number(OVRTX_DOME_INTENSITY)}\n"
            f"        asset inputs:texture:file = @./{sky_path.name}@\n"
            '        token inputs:texture:format = "latlong"\n'
            "        double3 xformOp:rotateXYZ = (270, 0, 0)\n"
            '        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]\n'
            "    }\n"
        )
        _write_point_instancer(
            stream,
            "StaticInstancer",
            model,
            data,
            static_geom_ids,
            material_ids,
            offsets,
        )
        _write_point_instancer(
            stream,
            "DynamicInstancer",
            model,
            data,
            dyn_geom_ids,
            material_ids,
            offsets,
        )
        cameras: list[str] = []
        for w in range(nworld):
            offset = offsets[w].astype(np.float64)
            cname = f"Camera_{w:04d}"
            cmat = _matrix(cam_pos + offset, cam_rot)
            stream.write(
                f'    def Camera "{cname}" (\n'
                '        prepend apiSchemas = ["OmniRtxCameraAutoExposureAPI_1", '
                '"OmniRtxCameraExposureAPI_1"]\n'
                "    ) {\n"
                f"        matrix4d xformOp:transform = {_format_matrix(cmat)}\n"
                '        uniform token[] xformOpOrder = ["xformOp:transform"]\n'
                "        float2 clippingRange = (0.01, 50)\n"
                "        float exposure = 0\n"
                "        float exposure:fStop = 5\n"
                "        float exposure:iso = 100\n"
                "        float exposure:responsivity = 1.1026709\n"
                "        float exposure:time = 0.02\n"
                f"        float focalLength = {_format_number(focal_length)}\n"
                f"        float horizontalAperture = {_format_number(horizontal_aperture)}\n"
                f"        float verticalAperture = {_format_number(vertical_aperture)}\n"
                "        float focusDistance = 2.35\n"
                "        float fStop = 0\n"
                "        bool omni:rtx:autoExposure:enabled = false\n"
                "    }\n"
            )
            cameras.append(f"</World/{cname}>")
        stream.write("}\n\n")
        stream.write(
            'def Scope "Render" {\n'
            '    def RenderProduct "MultiEnv" {\n'
            f"        int2 resolution = ({cols * width}, {rows * height})\n"
            f"        rel camera = [{', '.join(cameras)}]\n"
            "        rel orderedVars = [<LdrColor>]\n"
            '        token omni:rtx:background:source:type = "domeLight"\n'
            f"{rendermode_usda}"
            "        token[] omni:rtx:waitForEvents = [\n"
            '            "AllLoadingFinished", "OnlyOnFirstRequest"\n'
            "        ]\n"
            f"        uint[] deviceIds = [{int(device_ordinal)}]\n"
            '        def RenderVar "LdrColor" {\n'
            '            string sourceName = "LdrColor"\n'
            "        }\n"
            "    }\n"
            "}\n"
        )

    Sdf = _load_sdf()
    stage_layer = Sdf.Layer.FindOrOpen(str(stage_usda))
    if stage_layer is None:
        raise RuntimeError(f"Pixar USD rejected generated PointInstancer stage: {stage_usda}")
    stage_usdc = destination / "stage.usdc"
    stage_layer.Export(str(stage_usdc))
    stage_usda.unlink()

    return {
        "stage_path": stage_usdc,
        "cols": cols,
        "rows": rows,
        "env_offsets": offsets,
        "dyn_geom_ids": dyn_geom_ids,
        "dyn_instancer_path": "/World/DynamicInstancer",
        "render_product": "/Render/MultiEnv",
        "render_mode_token": render_mode_token,
    }


def create_ovrtx_renderer(
    model: mujoco.MjModel,
    warp_model,
    warp_data,
    *,
    width: int = 128,
    height: int = 128,
    camera_id: int = 0,
    render_mode: str = "minimal",
    use_shadows: bool = True,
    samples: int = 1,
    denoise: bool = False,
    max_bounces: int = 1,
    env_spacing: float | None = None,
    enabled_geom_groups: Sequence[int] = (0, 1, 2),
    capture_physics_graph: bool = True,
) -> dict[str, object]:
    """Attach a zero-copy GPU PointInstancer ``ovstage`` + ``ovrtx`` renderer to ``mujoco_warp``."""
    import ovrtx
    import ovstage

    wp.init()
    device = warp_data.geom_xpos.device
    if not device.is_cuda:
        raise RuntimeError("backend='ovrtx' requires a CUDA RTX GPU")
    device_ordinal = int(device.ordinal)

    nworld = int(warp_data.nworld)
    host_data = mujoco.MjData(model)
    host_data.qpos[:] = warp_data.qpos.numpy()[0]
    mujoco.mj_forward(model, host_data)

    tempdir = tempfile.TemporaryDirectory(prefix="mjrender-ovrtx-engine-")
    rtx_renderer = None
    stage = None
    dyn_path_list = None
    dyn_query = None
    try:
        stage_info = build_instanced_stage(
            Path(tempdir.name),
            model,
            host_data,
            nworld=nworld,
            width=int(width),
            height=int(height),
            camera_id=int(camera_id),
            render_mode=render_mode,
            use_shadows=use_shadows,
            samples=samples,
            denoise=denoise,
            max_bounces=max_bounces,
            env_spacing=env_spacing,
            enabled_geom_groups=enabled_geom_groups,
            device_ordinal=device_ordinal,
        )

        dyn_geom_ids: list[int] = stage_info["dyn_geom_ids"]  # type: ignore[assignment]
        n_inst = nworld * len(dyn_geom_ids)
        with wp.ScopedDevice(device):
            dyn_ids_wp = wp.array(dyn_geom_ids, dtype=wp.int32, device=device)
            env_offsets_wp = wp.array(stage_info["env_offsets"], dtype=wp.vec3, device=device)
            positions_wp = (
                wp.empty((n_inst, 3), dtype=wp.float32, device=device) if n_inst > 0 else None
            )
            orientations_wp = (
                wp.empty((n_inst, 4), dtype=wp.float16, device=device) if n_inst > 0 else None
            )
            rgb = wp.empty((nworld, int(height), int(width), 3), dtype=wp.uint8, device=device)

        cfg = ovrtx.RendererConfig(
            log_level="error",
            active_cuda_gpus=str(device_ordinal),
            keep_system_alive=True,
        )
        rtx_renderer = ovrtx.Renderer(cfg)
        stage = ovstage.Stage(f"mjrender-ovrtx-{id(warp_data)}")
        rtx_renderer.attach_ovstage(stage)
        ovstage.population.open_usd(
            stage,
            str(stage_info["stage_path"]),
            ordinal=1,
            time=0.0,
            domains=ovstage.PopulationDomain.RENDERING,
        )
        stage.advance_write_floor(1, ovstage.Scope.ALL).wait()

        cuda_placement = ovstage.Placement(
            device_type=ovstage.DLDeviceType.kDLCUDA, device_id=device_ordinal
        )
        positions_dlt = None
        orientations_dlt = None
        if n_inst > 0:
            path_dict = ovstage.PathDictionary(stage)
            dyn_path_list = path_dict.create_path_list_from_strings(
                [str(stage_info["dyn_instancer_path"])]
            )
            dyn_query = stage.query_from_path_list(dyn_path_list)
            positions_dlt = ovstage.typed_tensor_to_write(ovstage.make_dltensor(positions_wp))
            orientations_dlt = ovstage.typed_tensor_to_write(ovstage.make_dltensor(orientations_wp))
    except Exception:
        destroy_ovrtx_renderer(
            {
                "dyn_query": dyn_query,
                "dyn_path_list": dyn_path_list,
                "rtx_renderer": rtx_renderer,
                "ovstage": stage,
                "tempdir": tempdir,
            }
        )
        raise

    return {
        "backend": "ovrtx",
        "device": device,
        "model": model,
        "warp_model": warp_model,
        "warp_data": warp_data,
        "nworld": nworld,
        "ncam": 1,
        "width": int(width),
        "height": int(height),
        "cols": int(stage_info["cols"]),
        "rows": int(stage_info["rows"]),
        "render_rgb": True,
        "render_depth": False,
        "render_seg": False,
        "rgb": rgb,
        "depth": None,
        "seg": None,
        "rgb_host": None,
        "capture_physics_graph": bool(capture_physics_graph),
        "physics_graph_attempted": False,
        "step_graph": None,
        "render_graph": None,
        "step_and_render_graph": None,
        "rtx_renderer": rtx_renderer,
        "ovstage": stage,
        "dyn_path_list": dyn_path_list,
        "dyn_query": dyn_query,
        "dyn_ids_wp": dyn_ids_wp,
        "env_offsets_wp": env_offsets_wp,
        "positions_wp": positions_wp,
        "orientations_wp": orientations_wp,
        "positions_dlt": positions_dlt,
        "orientations_dlt": orientations_dlt,
        "cuda_placement": cuda_placement,
        "render_product": str(stage_info["render_product"]),
        "ordinal": 1,
        "dt": float(model.opt.timestep),
        "tempdir": tempdir,
    }


def render_ovrtx(renderer: dict[str, object], *, sync: bool = False) -> dict[str, wp.array]:
    """Push GPU poses into ``ovstage`` PointInstancer, step ``ovrtx``, and untile RGB zero-copy."""
    import ovrtx
    import ovstage

    device = renderer["device"]
    nworld = int(renderer["nworld"])
    width = int(renderer["width"])
    height = int(renderer["height"])
    cols = int(renderer["cols"])
    warp_data = renderer["warp_data"]
    dyn_ids_wp = renderer["dyn_ids_wp"]
    ordinal = int(renderer["ordinal"]) + 1
    renderer["ordinal"] = ordinal

    with wp.ScopedDevice(device):
        if len(dyn_ids_wp) > 0:
            wp.launch(
                pack_point_instancer_poses,
                dim=(nworld, len(dyn_ids_wp)),
                inputs=[
                    warp_data.geom_xpos,
                    warp_data.geom_xquat,
                    dyn_ids_wp,
                    renderer["env_offsets_wp"],
                ],
                outputs=[renderer["positions_wp"], renderer["orientations_wp"]],
                device=device,
            )
            stream_ptr = wp.get_stream(device).cuda_stream
            writes = [
                ovstage.WriteDesc(
                    attribute="positions",
                    tensors=[renderer["positions_dlt"]],
                    is_array=True,
                    semantic=ovstage.AttributeSemantic.POINT,
                    attribute_mode=ovstage.AttributeMode.FORCE,
                    cuda_stream=stream_ptr,
                ),
                ovstage.WriteDesc(
                    attribute="orientations",
                    tensors=[renderer["orientations_dlt"]],
                    is_array=True,
                    semantic=ovstage.AttributeSemantic.QUATERNION,
                    attribute_mode=ovstage.AttributeMode.FORCE,
                    cuda_stream=stream_ptr,
                ),
            ]
            renderer["ovstage"].write_attributes(
                renderer["dyn_query"],
                writes,
                ordinal=ordinal,
                placement=renderer["cuda_placement"],
            ).wait()
        renderer["ovstage"].advance_write_floor(ordinal, ovstage.Scope.ALL).wait()

        render_product = str(renderer["render_product"])
        products = renderer["rtx_renderer"].step(
            render_products={render_product},
            delta_time=float(renderer["dt"]),
            ordinal=ordinal,
        )
        try:
            mapping = (
                products[render_product]
                .frames[0]
                .render_vars[f"{render_product}/LdrColor"]
                .map(device=ovrtx.Device.CUDA)
            )
            try:
                src = wp.from_dlpack(mapping)
                wp.launch(
                    untile_rgba_to_rgb,
                    dim=(nworld, height, width),
                    inputs=[src, cols, height, width],
                    outputs=[renderer["rgb"]],
                    device=device,
                )
                wp.synchronize_stream(wp.get_stream(device))
                del src
            finally:
                mapping.unmap()
        finally:
            if hasattr(products, "release"):
                products.release()
        if sync:
            wp.synchronize_device(device)
    return {"rgb": renderer["rgb"]}


def destroy_ovrtx_renderer(renderer: dict[str, object]) -> None:
    """Release native ``ovstage`` and ``ovrtx`` handles cleanly."""
    for key in ("dyn_query", "dyn_path_list"):
        handle = renderer.get(key)
        if handle is not None:
            with contextlib.suppress(Exception):
                handle.release()
            renderer[key] = None
    rtx_renderer = renderer.get("rtx_renderer")
    stage = renderer.get("ovstage")
    if rtx_renderer is not None:
        if stage is not None:
            with contextlib.suppress(Exception):
                rtx_renderer.detach_ovstage()
        with contextlib.suppress(Exception):
            rtx_renderer.destroy()
        renderer["rtx_renderer"] = None
    if stage is not None:
        with contextlib.suppress(Exception):
            stage.destroy()
        renderer["ovstage"] = None
    tempdir = renderer.get("tempdir")
    if tempdir is not None:
        with contextlib.suppress(Exception):
            tempdir.cleanup()
        renderer["tempdir"] = None
