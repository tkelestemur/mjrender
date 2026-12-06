"""Tests for the zero-copy mujoco_warp batched rendering API and GPU kernels."""

from __future__ import annotations

import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import mjrender
from mjrender.pixels import (
    packed_rgb_batch,
    packed_rgb_native,
    packed_rgb_native_unit,
    transform_mesh_normals,
    transform_mesh_vertices,
)
from mjrender.scene import create_model_and_data


def test_engine_renders_batched_rgb_depth_seg_and_steps_physics():
    wp.init()
    model, host_data = create_model_and_data(32, 24)
    warp_model = mjw.put_model(model)
    warp_data = mjw.put_data(model, host_data, nworld=2)

    renderer = mjrender.create_renderer(
        model,
        warp_model,
        warp_data,
        backend="warp",
        width=32,
        height=24,
        cameras=("evaluation_camera",),
        render_rgb=True,
        render_depth=True,
        render_seg=True,
        capture_graph=False,
        capture_physics_graph=False,
    )
    out = mjrender.render(renderer, sync=True)
    assert out["rgb"].shape == (2, 24, 32, 3)
    assert out["rgb"].dtype == wp.uint8
    assert out["depth"].shape == (2, 24, 32)
    assert out["depth"].dtype == wp.float32
    assert out["seg"].shape == (2, 24, 32, 2)
    assert out["seg"].dtype == wp.int32

    # DLPack export works zero-copy.
    capsule = mjrender.to_dlpack(out["rgb"])
    roundtrip = wp.from_dlpack(capsule)
    assert roundtrip.shape == out["rgb"].shape

    # Step physics and verify world state advances and renders cleanly.
    qpos_before = warp_data.qpos.numpy().copy()
    stepped = mjrender.step_and_render(renderer, n_substeps=2, sync=True)
    assert stepped["rgb"].shape == (2, 24, 32, 3)
    host = mjrender.read_host(renderer)
    assert host["rgb"].shape == (2, 24, 32, 3)
    assert host["rgb"].dtype == np.uint8
    assert np.any(host["rgb"] > 0)
    assert host["depth"].shape == (2, 24, 32)
    assert np.any(host["depth"] > 0)
    assert not np.allclose(warp_data.qpos.numpy(), qpos_before)


def test_engine_rejects_optix_on_cpu_without_silent_fallback():
    wp.init()
    model, host_data = create_model_and_data(16, 16)
    with wp.ScopedDevice("cpu"):
        warp_model = mjw.put_model(model)
        warp_data = mjw.put_data(model, host_data, nworld=1)
        with pytest.raises(RuntimeError, match="silent fallback"):
            mjrender.create_renderer(
                model,
                warp_model,
                warp_data,
                backend="warp-optix",
                width=16,
                height=16,
            )


def test_packed_rgb_native_and_unit_kernels_match_batch():
    wp.init()
    packed_np = np.array([[0x00FF8040, 0x00102030, 0x00ABCDEF, 0x00000000]], dtype=np.uint32)
    offsets_np = np.array([0], dtype=np.int32)
    cameras_np = np.array([0], dtype=np.int32)

    packed = wp.array(packed_np, dtype=wp.uint32, device="cpu")
    offsets = wp.array(offsets_np, dtype=wp.int32, device="cpu")
    cameras = wp.array(cameras_np, dtype=wp.int32, device="cpu")

    out_native = wp.empty((1, 2, 2, 3), dtype=wp.uint8, device="cpu")
    out_batch = wp.empty((1, 2, 2, 3), dtype=wp.uint8, device="cpu")
    wp.launch(
        packed_rgb_native,
        dim=(1, 1, 2, 2),
        inputs=[packed, offsets, cameras, 1, 2, 0.42],
        outputs=[out_native],
        device="cpu",
    )
    wp.launch(
        packed_rgb_batch,
        dim=(1, 1, 2, 2),
        inputs=[packed, offsets, cameras, 1, 2, 1, 0.42],
        outputs=[out_batch],
        device="cpu",
    )
    np.testing.assert_array_equal(out_native.numpy(), out_batch.numpy())

    out_unit = wp.empty((1, 2, 2, 3), dtype=wp.uint8, device="cpu")
    wp.launch(
        packed_rgb_native_unit,
        dim=(1, 1, 2, 2),
        inputs=[packed, offsets, cameras, 1, 2],
        outputs=[out_unit],
        device="cpu",
    )
    expected_unit = np.array(
        [[[[255, 128, 64], [16, 32, 48]], [[171, 205, 239], [0, 0, 0]]]],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(out_unit.numpy(), expected_unit)


def test_transform_mesh_kernels_match_numpy():
    wp.init()
    verts = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, -1.0]], dtype=np.float32)
    norms = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    pos = np.array([[[1.5, -0.5, 2.0]]], dtype=np.float32)
    rot = np.array([[[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]], dtype=np.float32)

    out_v = wp.empty(verts.size, dtype=wp.float32, device="cpu")
    out_n = wp.empty(norms.size, dtype=wp.float32, device="cpu")
    wp.launch(
        transform_mesh_vertices,
        dim=len(verts),
        inputs=[
            wp.array(verts, dtype=wp.vec3, device="cpu"),
            wp.array(pos, dtype=wp.vec3, device="cpu"),
            wp.array(rot, dtype=wp.mat33, device="cpu"),
            0,
            0,
        ],
        outputs=[out_v],
        device="cpu",
    )
    wp.launch(
        transform_mesh_normals,
        dim=len(norms),
        inputs=[
            wp.array(norms, dtype=wp.vec3, device="cpu"),
            wp.array(rot, dtype=wp.mat33, device="cpu"),
            0,
            0,
        ],
        outputs=[out_n],
        device="cpu",
    )
    np.testing.assert_allclose(
        out_v.numpy().reshape(-1, 3), verts @ rot[0, 0].T + pos[0, 0], atol=1e-6
    )
    np.testing.assert_allclose(out_n.numpy().reshape(-1, 3), norms @ rot[0, 0].T, atol=1e-6)
