"""Tests for the zero-copy mujoco_warp batched rendering API and GPU kernels."""

from __future__ import annotations

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import mjrender
from mjrender.pixels import (
    pack_point_instancer_poses,
    packed_rgb_batch,
    packed_rgb_native,
    packed_rgb_native_unit,
    transform_mesh_normals,
    transform_mesh_vertices,
    untile_rgba_to_rgb,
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


def test_pack_point_instancer_and_untile_kernels():
    wp.init()
    pos = np.array([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]], dtype=np.float32)
    quat = np.array([[[1.0, 0.0, 0.0, 0.0]], [[0.7071, 0.0, 0.0, 0.7071]]], dtype=np.float32)
    dyn = np.array([0], dtype=np.int32)
    offsets = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]], dtype=np.float32)

    out_pos = wp.empty((2, 3), dtype=wp.float32, device="cpu")
    out_quat = wp.empty((2, 4), dtype=wp.float16, device="cpu")
    wp.launch(
        pack_point_instancer_poses,
        dim=(2, 1),
        inputs=[
            wp.array(pos, dtype=wp.vec3, device="cpu"),
            wp.array(quat, dtype=wp.quat, device="cpu"),
            wp.array(dyn, dtype=wp.int32, device="cpu"),
            wp.array(offsets, dtype=wp.vec3, device="cpu"),
        ],
        outputs=[out_pos, out_quat],
        device="cpu",
    )
    np.testing.assert_allclose(out_pos.numpy(), [[1.0, 2.0, 3.0], [12.0, 5.0, 6.0]], atol=1e-5)
    np.testing.assert_allclose(
        out_quat.numpy().astype(np.float32),
        [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.7071, 0.7071]],
        atol=2e-3,
    )

    # Test 2x1 tiled RGBA -> (2, 2, 2, 3) RGB untile
    tiled = np.zeros((2, 4, 4), dtype=np.uint8)
    tiled[:, :2, :3] = [10, 20, 30]
    tiled[:, 2:, :3] = [40, 50, 60]
    out_rgb = wp.empty((2, 2, 2, 3), dtype=wp.uint8, device="cpu")
    wp.launch(
        untile_rgba_to_rgb,
        dim=(2, 2, 2),
        inputs=[wp.array(tiled, dtype=wp.uint8, device="cpu"), 2, 2, 2],
        outputs=[out_rgb],
        device="cpu",
    )
    assert np.all(out_rgb.numpy()[0] == [10, 20, 30])
    assert np.all(out_rgb.numpy()[1] == [40, 50, 60])


def test_ovrtx_point_instancer_stage_builder(tmp_path):
    from mjrender.ovrtx_engine import build_instanced_stage

    model, data = create_model_and_data(64, 64)
    info = build_instanced_stage(
        tmp_path, model, data, nworld=4, width=64, height=64, camera_id=0, render_mode="minimal"
    )
    assert info["stage_path"].is_file()
    assert (info["cols"], info["rows"]) == (2, 2)
    assert len(info["dyn_geom_ids"]) == 21
    assert info["render_mode_token"] == "MinimalRendering"


def test_create_renderer_preserves_initial_physics_state_and_validates_args():
    wp.init()
    model, host_data = create_model_and_data(32, 32)
    with wp.ScopedDevice("cpu"):
        wm = mjw.put_model(model)
        wd = mjw.put_data(model, host_data, nworld=2)
        qpos_before = wd.qpos.numpy().copy()
        time_before = wd.time.numpy().copy()

        renderer = mjrender.create_renderer(model, wm, wd, backend="warp", width=32, height=32)
        np.testing.assert_array_equal(wd.qpos.numpy(), qpos_before)
        np.testing.assert_array_equal(wd.time.numpy(), time_before)
        mjrender.destroy_renderer(renderer)

        with pytest.raises(ValueError, match="positive"):
            mjrender.create_renderer(model, wm, wd, width=0, height=32)
        with pytest.raises(ValueError, match="render_rgb=True only"):
            mjrender.create_renderer(
                model, wm, wd, backend="ovrtx", width=32, height=32, render_depth=True
            )


def test_dropin_arbitrary_mujoco_scene_geoms_and_ovrtx_stage(tmp_path):
    from mjrender.ovrtx_engine import _model_geom_mesh, build_instanced_stage

    xml = """
    <mujoco model="custom_dropin">
      <worldbody>
        <camera name="main" pos="0 -2.5 1.2" xyaxes="1 0 0 0 0.4 0.9"/>
        <geom name="ground" type="plane" size="5 5 0.1" rgba="0.3 0.5 0.3 1"/>
        <geom name="hidden" type="box" pos="0 0 0.5" size="0.2 0.2 0.2" rgba="1 0 0 0"/>
        <geom name="ball" type="sphere" pos="-0.5 0 0.3" size="0.2" rgba="0.9 0.2 0.2 1"/>
        <geom name="egg" type="ellipsoid" pos="0.5 0 0.3"
              size="0.15 0.25 0.1" rgba="0.2 0.2 0.9 1"/>
        <body name="pendulum" pos="0 0 0.8">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom name="rod" type="capsule" size="0.05 0.25" rgba="0.9 0.7 0.1 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Verify sphere is a full 3D sphere (not flattened on Y/Z), ellipsoid and capsule work.
    ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    egg_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "egg")
    rod_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rod")
    ball_verts, _, _ = _model_geom_mesh(model, ball_id)
    egg_verts, _, _ = _model_geom_mesh(model, egg_id)
    rod_verts, _, _ = _model_geom_mesh(model, rod_id)
    np.testing.assert_allclose(ball_verts.max(axis=0), [0.2, 0.2, 0.2], atol=1e-2)
    np.testing.assert_allclose(egg_verts.max(axis=0), [0.15, 0.25, 0.1], atol=1e-2)
    np.testing.assert_allclose(rod_verts.max(axis=0), [0.05, 0.05, 0.30], atol=1e-2)

    # Verify Warp engine drop-in rendering + physics step on this arbitrary scene.
    wp.init()
    with wp.ScopedDevice("cpu"):
        wm = mjw.put_model(model)
        wd = mjw.put_data(model, data, nworld=2)
        renderer = mjrender.create_renderer(
            model, wm, wd, backend="warp", width=32, height=32, render_depth=True
        )
        obs = mjrender.step_and_render(renderer, n_substeps=1)
        assert obs["rgb"].shape == (2, 32, 32, 3)
        assert np.any(obs["rgb"].numpy() > 0)
        assert obs["depth"].shape == (2, 32, 32)
        mjrender.destroy_renderer(renderer)

    # Verify ovrtx stage builder filters hidden alpha=0 geom, keeps dynamic rod, uses solid floor.
    info = build_instanced_stage(tmp_path, model, data, nworld=2, width=32, height=32, camera_id=0)
    assert info["stage_path"].is_file()
    assert info["dyn_geom_ids"] == [rod_id]
    assert not (tmp_path / "floor_checker.png").exists()
