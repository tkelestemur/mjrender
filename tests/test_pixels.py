"""Check device kernels against the previous color response and known image layouts."""

import numpy as np
import pytest
import warp as wp

from mjrender import pixels

DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("supersample", [1, 2, 3])
def test_packed_rgb_preserves_channels_worlds_offsets_and_exposure(device, supersample):
    rng = np.random.default_rng(42)
    source = rng.integers(0, 256, (2, 3 * supersample, 5 * supersample, 3), dtype=np.uint8)
    values = source.astype(np.uint32)
    packed = (values[..., 0] << 16) | (values[..., 1] << 8) | values[..., 2]
    packed = np.pad(packed.reshape(2, -1), ((0, 0), (7, 0)), constant_values=0xFF00FF)
    output = wp.empty((2, 3, 5, 3), dtype=wp.uint8, device=device)
    wp.launch(
        pixels.packed_rgb,
        dim=(2, 3, 5),
        inputs=[
            wp.array(packed, dtype=wp.uint32, device=device),
            wp.array([0, 7], dtype=int, device=device),
            1,
            5 * supersample,
            supersample,
            0.42,
        ],
        outputs=[output],
        device=device,
    )
    reference = np.rint(source.astype(np.float32) * (1 / 255) * 0.42 * 255)
    reference = reference.reshape(2, 3, supersample, 5, supersample, 3).mean(axis=(2, 4))
    np.testing.assert_array_equal(output.numpy(), np.rint(reference).astype(np.uint8))
    assert output.dtype == wp.uint8
    assert output.size == 2 * 3 * 5 * 3


@pytest.mark.parametrize("device", DEVICES)
def test_gamma_matches_previous_response_for_every_input_byte(device):
    source = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
    output = pixels.rgb_buffer(256, 1, device=device)
    wp.launch(
        pixels.gamma_rgb,
        dim=output.shape,
        inputs=[wp.array(source, dtype=wp.uint8, device=device), 0.85],
        outputs=[output],
        device=device,
    )
    reference = np.rint(np.power(source.astype(np.float32) / 255, 0.85) * 255).astype(np.uint8)
    np.testing.assert_array_equal(output.numpy(), reference)


@pytest.mark.parametrize("device", DEVICES)
def test_composition_places_tiles_and_blends_static_overlay(device):
    source = np.full((2, 3, 3), [20, 40, 60], dtype=np.uint8)
    overlay = np.zeros((4, 6, 4), dtype=np.uint8)
    overlay[2, 3] = [100, 120, 140, 255]
    overlay[3, 4] = [100, 120, 140, 128]
    output = wp.zeros((4, 6, 3), dtype=wp.uint8, device=device)
    wp.launch(
        pixels.compose_tile,
        dim=source.shape,
        inputs=[
            wp.array(source, dtype=wp.uint8, device=device),
            wp.array(overlay, dtype=wp.uint8, device=device),
            3,
            2,
        ],
        outputs=[output],
        device=device,
    )
    actual = pixels.read_rgb(output, pixels.rgb_host_buffer(output))
    np.testing.assert_array_equal(actual[:2], 0)
    np.testing.assert_array_equal(actual[2, 3], [100, 120, 140])
    np.testing.assert_array_equal(actual[3, 4], [60, 80, 100])
    np.testing.assert_array_equal(actual[3, 5], [20, 40, 60])
