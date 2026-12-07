"""Device-side RGB processing; only finished uint8 pixels cross back to the host."""

from __future__ import annotations

import warp as wp

wp.set_module_options({"enable_backward": False})
_Values8 = wp.types.vector(length=8, dtype=wp.float32)


@wp.func
def _byte(value: float):
    return wp.uint8(wp.rint(wp.clamp(value, 0.0, 255.0)))


@wp.kernel
def packed_rgb(
    packed: wp.array2d[wp.uint32],
    offsets: wp.array[int],
    camera: int,
    render_width: int,
    supersample: int,
    exposure: float,
    output: wp.array4d[wp.uint8],
):
    world, y, x = wp.tid()
    color = wp.vec3(0.0)
    for sy in range(supersample):
        for sx in range(supersample):
            pixel = offsets[camera] + (y * supersample + sy) * render_width + x * supersample + sx
            value = packed[world, pixel]
            # Match get_rgb's channel order and exposure/quantization before filtering.
            for channel in range(3):
                shift = wp.uint32((2 - channel) * 8)
                sample = float((value >> shift) & wp.uint32(255)) * (1.0 / 255.0)
                color[channel] += float(_byte(wp.clamp(sample * exposure, 0.0, 1.0) * 255.0))
    for channel in range(3):
        output[world, y, x, channel] = _byte(color[channel] / float(supersample * supersample))


@wp.kernel
def packed_rgb_native(
    packed: wp.array2d[wp.uint32],
    offsets: wp.array[wp.int32],
    cameras: wp.array[wp.int32],
    ncam: int,
    width: int,
    exposure: float,
    output: wp.array4d[wp.uint8],
):
    """Unpack native-resolution (supersample=1) packed RGB into (nworld*ncam, H, W, 3)."""
    world, cam_slot, y, x = wp.tid()
    camera = cameras[cam_slot]
    value = packed[world, offsets[camera] + y * width + x]
    slot = world * ncam + cam_slot
    r = float((value >> wp.uint32(16)) & wp.uint32(255)) * exposure
    g = float((value >> wp.uint32(8)) & wp.uint32(255)) * exposure
    b = float(value & wp.uint32(255)) * exposure
    output[slot, y, x, 0] = _byte(r)
    output[slot, y, x, 1] = _byte(g)
    output[slot, y, x, 2] = _byte(b)


@wp.kernel
def packed_rgb_native_unit(
    packed: wp.array2d[wp.uint32],
    offsets: wp.array[wp.int32],
    cameras: wp.array[wp.int32],
    ncam: int,
    width: int,
    output: wp.array4d[wp.uint8],
):
    """Pure integer unpack for native-resolution RGB when exposure == 1.0."""
    world, cam_slot, y, x = wp.tid()
    camera = cameras[cam_slot]
    value = packed[world, offsets[camera] + y * width + x]
    slot = world * ncam + cam_slot
    output[slot, y, x, 0] = wp.uint8((value >> wp.uint32(16)) & wp.uint32(255))
    output[slot, y, x, 1] = wp.uint8((value >> wp.uint32(8)) & wp.uint32(255))
    output[slot, y, x, 2] = wp.uint8(value & wp.uint32(255))


@wp.kernel
def packed_rgb_batch(
    packed: wp.array2d[wp.uint32],
    offsets: wp.array[wp.int32],
    cameras: wp.array[wp.int32],
    ncam: int,
    render_width: int,
    supersample: int,
    exposure: float,
    output: wp.array4d[wp.uint8],
):
    """Box-filtered supersampled unpack into (nworld*ncam, H, W, 3)."""
    world, cam_slot, y, x = wp.tid()
    camera = cameras[cam_slot]
    base = offsets[camera]
    slot = world * ncam + cam_slot
    color = wp.vec3(0.0)
    for sy in range(supersample):
        row = base + (y * supersample + sy) * render_width + x * supersample
        for sx in range(supersample):
            value = packed[world, row + sx]
            r = float((value >> wp.uint32(16)) & wp.uint32(255)) * exposure
            g = float((value >> wp.uint32(8)) & wp.uint32(255)) * exposure
            b = float(value & wp.uint32(255)) * exposure
            color[0] += float(_byte(r))
            color[1] += float(_byte(g))
            color[2] += float(_byte(b))
    inv = 1.0 / float(supersample * supersample)
    output[slot, y, x, 0] = _byte(color[0] * inv)
    output[slot, y, x, 1] = _byte(color[1] * inv)
    output[slot, y, x, 2] = _byte(color[2] * inv)


@wp.kernel
def extract_depth_batch(
    depth_data: wp.array2d[float],
    offsets: wp.array[wp.int32],
    cameras: wp.array[wp.int32],
    ncam: int,
    render_width: int,
    supersample: int,
    output: wp.array3d[float],
):
    """Extract per-camera metric depth into (nworld*ncam, H, W) float32 on device."""
    world, cam_slot, y, x = wp.tid()
    camera = cameras[cam_slot]
    pixel = offsets[camera] + (y * supersample) * render_width + x * supersample
    output[world * ncam + cam_slot, y, x] = depth_data[world, pixel]


@wp.kernel
def extract_seg_batch(
    seg_data: wp.array2d[wp.vec2i],
    offsets: wp.array[wp.int32],
    cameras: wp.array[wp.int32],
    ncam: int,
    render_width: int,
    supersample: int,
    output: wp.array4d[wp.int32],
):
    """Extract per-camera segmentation (geom_id, body_id) into (nworld*ncam, H, W, 2)."""
    world, cam_slot, y, x = wp.tid()
    camera = cameras[cam_slot]
    pixel = offsets[camera] + (y * supersample) * render_width + x * supersample
    seg = seg_data[world, pixel]
    slot = world * ncam + cam_slot
    output[slot, y, x, 0] = seg[0]
    output[slot, y, x, 1] = seg[1]


@wp.kernel
def transform_mesh_vertices(
    local_vertices: wp.array[wp.vec3],
    geom_xpos: wp.array2d[wp.vec3],
    geom_xmat: wp.array2d[wp.mat33],
    world_id: int,
    geom_id: int,
    out_vertices: wp.array[float],
):
    """Transform local mesh vertices into world space directly on GPU for DLPack renderers."""
    i = wp.tid()
    v = geom_xmat[world_id, geom_id] * local_vertices[i] + geom_xpos[world_id, geom_id]
    base = i * 3
    out_vertices[base + 0] = v[0]
    out_vertices[base + 1] = v[1]
    out_vertices[base + 2] = v[2]


@wp.kernel
def transform_mesh_normals(
    local_normals: wp.array[wp.vec3],
    geom_xmat: wp.array2d[wp.mat33],
    world_id: int,
    geom_id: int,
    out_normals: wp.array[float],
):
    """Rotate local vertex normals into world space directly on GPU for DLPack renderers."""
    i = wp.tid()
    n = geom_xmat[world_id, geom_id] * local_normals[i]
    base = i * 3
    out_normals[base + 0] = n[0]
    out_normals[base + 1] = n[1]
    out_normals[base + 2] = n[2]


@wp.kernel
def pack_usd_world_matrices(
    geom_xpos: wp.array2d[wp.vec3],
    geom_xquat: wp.array2d[wp.quat],
    dyn_geom_ids: wp.array[wp.int32],
    env_offsets: wp.array[wp.vec3],
    out_matrices: wp.array3d[wp.float64],
):
    """Pack MuJoCo Warp (pos, wxyz quat) poses into row-vector 4x4 USD world matrices on GPU."""
    world, idx = wp.tid()
    geom_id = dyn_geom_ids[idx]
    slot = world * dyn_geom_ids.shape[0] + idx
    q = geom_xquat[world, geom_id]
    qw = q[0]
    qx = q[1]
    qy = q[2]
    qz = q[3]
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qz * qw)
    r02 = 2.0 * (qx * qz + qy * qw)
    r10 = 2.0 * (qx * qy + qz * qw)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qx * qw)
    r20 = 2.0 * (qx * qz - qy * qw)
    r21 = 2.0 * (qy * qz + qx * qw)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    pos = geom_xpos[world, geom_id] + env_offsets[world]
    out_matrices[slot, 0, 0] = wp.float64(r00)
    out_matrices[slot, 0, 1] = wp.float64(r10)
    out_matrices[slot, 0, 2] = wp.float64(r20)
    out_matrices[slot, 0, 3] = wp.float64(0.0)
    out_matrices[slot, 1, 0] = wp.float64(r01)
    out_matrices[slot, 1, 1] = wp.float64(r11)
    out_matrices[slot, 1, 2] = wp.float64(r21)
    out_matrices[slot, 1, 3] = wp.float64(0.0)
    out_matrices[slot, 2, 0] = wp.float64(r02)
    out_matrices[slot, 2, 1] = wp.float64(r12)
    out_matrices[slot, 2, 2] = wp.float64(r22)
    out_matrices[slot, 2, 3] = wp.float64(0.0)
    out_matrices[slot, 3, 0] = wp.float64(pos[0])
    out_matrices[slot, 3, 1] = wp.float64(pos[1])
    out_matrices[slot, 3, 2] = wp.float64(pos[2])
    out_matrices[slot, 3, 3] = wp.float64(1.0)


@wp.kernel
def pack_point_instancer_poses(
    geom_xpos: wp.array2d[wp.vec3],
    geom_xquat: wp.array2d[wp.quat],
    dyn_geom_ids: wp.array[wp.int32],
    env_offsets: wp.array[wp.vec3],
    out_positions: wp.array2d[wp.float32],
    out_orientations: wp.array2d[wp.float16],
):
    """Pack MuJoCo Warp poses into USD PointInstancer (point3f[], quath[] xyzw) on GPU."""
    world, idx = wp.tid()
    geom_id = dyn_geom_ids[idx]
    slot = world * dyn_geom_ids.shape[0] + idx
    pos = geom_xpos[world, geom_id] + env_offsets[world]
    out_positions[slot, 0] = pos[0]
    out_positions[slot, 1] = pos[1]
    out_positions[slot, 2] = pos[2]
    q = geom_xquat[world, geom_id]
    # Fabric GfQuath stores (imag.x, imag.y, imag.z, real.w).
    out_orientations[slot, 0] = wp.float16(q[1])
    out_orientations[slot, 1] = wp.float16(q[2])
    out_orientations[slot, 2] = wp.float16(q[3])
    out_orientations[slot, 3] = wp.float16(q[0])


@wp.kernel
def untile_rgba_to_rgb(
    source: wp.array3d[wp.uint8],
    cols: int,
    height: int,
    width: int,
    output: wp.array4d[wp.uint8],
):
    """Un-tile a packed RGBA tiled render product into (nworld, H, W, 3) RGB uint8 on GPU."""
    world, y, x = wp.tid()
    row = world // cols
    col = world - row * cols
    sy = row * height + y
    sx = col * width + x
    output[world, y, x, 0] = source[sy, sx, 0]
    output[world, y, x, 1] = source[sy, sx, 1]
    output[world, y, x, 2] = source[sy, sx, 2]


@wp.kernel
def gamma_rgb(source: wp.array3d[wp.uint8], gamma: float, output: wp.array3d[wp.uint8]):
    y, x, channel = wp.tid()
    output[y, x, channel] = _byte(wp.pow(float(source[y, x, channel]) / 255.0, gamma) * 255.0)


@wp.kernel
def copy_rgb(source: wp.array3d[wp.uint8], output: wp.array3d[wp.uint8]):
    y, x, channel = wp.tid()
    output[y, x, channel] = source[y, x, channel]


@wp.func
def _neighbor_median(source: wp.array3d[float], y: int, x: int, channel: int):
    values = _Values8(0.0)
    index = int(0)  # noqa: UP018 - mutable loop variable in Warp's code generator
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dy != 0 or dx != 0:
                sy = wp.clamp(y + dy, 0, source.shape[0] - 1)
                sx = wp.clamp(x + dx, 0, source.shape[1] - 1)
                values[index] = source[sy, sx, channel]
                index += 1
    for i in range(1, 8):
        for j in range(i, 0, -1):
            if values[j] < values[j - 1]:
                temporary = values[j]
                values[j] = values[j - 1]
                values[j - 1] = temporary
    return 0.5 * (values[3] + values[4])


@wp.kernel
def filmic_rgb(source: wp.array3d[float], exposure: float, output: wp.array3d[wp.uint8]):
    y, x = wp.tid()
    linear = wp.vec3(source[y, x, 0], source[y, x, 1], source[y, x, 2])
    median = wp.vec3(
        _neighbor_median(source, y, x, 0),
        _neighbor_median(source, y, x, 1),
        _neighbor_median(source, y, x, 2),
    )
    weights = wp.vec3(0.2126, 0.7152, 0.0722)
    if wp.dot(linear, weights) > 5.0 * wp.dot(median, weights) + 1.0 and wp.max(linear) > 8.0:
        linear = median
    for channel in range(3):
        value = wp.max(0.0, linear[channel] * exposure)
        mapped = (value * (2.51 * value + 0.03)) / (value * (2.43 * value + 0.59) + 0.14)
        mapped = wp.clamp(mapped, 0.0, 1.0)
        srgb = 12.92 * mapped
        if mapped > 0.0031308:
            srgb = 1.055 * wp.pow(mapped, 1.0 / 2.4) - 0.055
        output[y, x, channel] = _byte(srgb * 255.0)


@wp.kernel
def compose_tile(
    source: wp.array3d[wp.uint8],
    overlay: wp.array3d[wp.uint8],
    left: int,
    top: int,
    output: wp.array3d[wp.uint8],
):
    y, x, channel = wp.tid()
    alpha = float(overlay[top + y, left + x, 3]) / 255.0
    value = float(source[y, x, channel]) * (1.0 - alpha)
    value += float(overlay[top + y, left + x, channel]) * alpha
    output[top + y, left + x, channel] = _byte(value)


def pixel_device():
    """Use CUDA when available; the same kernels support portable CPU-only checkouts."""
    wp.init()
    return wp.get_device("cuda:0" if wp.is_cuda_available() else "cpu")


def rgb_buffer(width: int, height: int, *, device=None):
    return wp.empty((height, width, 3), dtype=wp.uint8, device=device or pixel_device())


def rgb_host_buffer(device_buffer):
    return wp.empty(
        device_buffer.shape,
        dtype=wp.uint8,
        device="cpu",
        pinned=device_buffer.device.is_cuda,
    )


def read_rgb(device_buffer, host_buffer):
    """Copy into reusable pinned storage. The returned view lasts until the next frame."""
    wp.copy(host_buffer, device_buffer)
    if device_buffer.device.is_cuda:
        wp.synchronize_device(device_buffer.device)
    return host_buffer.numpy()
