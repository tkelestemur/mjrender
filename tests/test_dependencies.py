"""Keep isolated worker locks and reported runtime versions in sync."""

import tomllib
from pathlib import Path

import pytest

from mjrender.backends import mujoco_warp_optix, ovrtx

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("backend", ("warp", "warp-optix", "ovrtx"))
def test_shared_runtime_dependencies_match_the_main_lock(backend):
    main = tomllib.loads((ROOT / "uv.lock").read_text())
    remote = tomllib.loads((ROOT / "runtime" / backend / "uv.lock").read_text())
    versions = {package["name"]: package["version"] for package in main["package"]}
    for package in remote["package"]:
        if package["name"] in versions:
            assert package["version"] == versions[package["name"]], package["name"]


def test_reported_remote_versions_match_runtime_pins():
    for backend, pins in (
        (
            "warp-optix",
            {
                "mujoco-warp": mujoco_warp_optix.MUJOCO_WARP_VERSION,
                "warp-optix": mujoco_warp_optix.WARP_OPTIX_VERSION,
            },
        ),
        ("ovrtx", {"ovrtx": ovrtx.OVRTX_VERSION, "ovstage": ovrtx.OVSTAGE_VERSION}),
    ):
        project = tomllib.loads((ROOT / "runtime" / backend / "pyproject.toml").read_text())
        lock = tomllib.loads((ROOT / "runtime" / backend / "uv.lock").read_text())
        locked = {package["name"]: package["version"] for package in lock["package"]}
        for name, version in pins.items():
            assert f"{name}=={version}" in project["project"]["dependencies"]
            assert locked[name] == version


def test_python_version_support_covers_312_through_314():
    for rel in (
        Path("pyproject.toml"),
        Path("runtime/warp/pyproject.toml"),
        Path("runtime/ovrtx/pyproject.toml"),
    ):
        project = tomllib.loads((ROOT / rel).read_text())
        assert project["project"]["requires-python"] == ">=3.12,<3.15", rel
        lock = tomllib.loads((ROOT / rel.parent / "uv.lock").read_text())
        assert lock["requires-python"] == ">=3.12, <3.15", rel
    assert not (ROOT / ".python-version").exists()
