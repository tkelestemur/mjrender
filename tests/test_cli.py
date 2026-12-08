from pathlib import Path
from types import SimpleNamespace

import pytest

from mjrender import cli

EXPECTED_BACKENDS = ("opengl", "warp", "warp-optix", "ovrtx")


def _recording_function(calls, name, result=None):
    def record(*args, **kwargs):
        calls.append((name, args, kwargs))
        return result if result is not None else {"backend": name}

    return record


def test_status_probes_all_four_backends(monkeypatch):
    calls = []
    modules = {
        backend: SimpleNamespace(
            backend_status=_recording_function(
                calls,
                backend,
                {"backend": backend, "available": True},
            )
        )
        for backend in EXPECTED_BACKENDS
    }
    monkeypatch.setattr(cli, "_module", modules.__getitem__)

    result = cli.run_status()

    assert tuple(cli.BACKEND_MODULES) == EXPECTED_BACKENDS
    assert tuple(result) == EXPECTED_BACKENDS
    assert calls == [
        ("opengl", (), {}),
        ("warp", ("render-host",), {}),
        ("warp-optix", ("render-host",), {}),
        ("ovrtx", ("render-host",), {}),
    ]


def test_registry_uses_installable_package_module_paths():
    assert cli.BACKEND_MODULES == {
        "opengl": "mjrender.backends.mujoco_opengl",
        "warp": "mjrender.backends.mujoco_warp",
        "warp-optix": "mjrender.backends.mujoco_warp_optix",
        "ovrtx": "mjrender.backends.ovrtx",
    }


@pytest.mark.parametrize(
    ("command", "expected_mode"),
    (
        ("still", "pathtraced"),
        ("live", "realtime"),
        ("record", "pathtraced"),
        ("benchmark", "pathtraced"),
    ),
)
def test_render_mode_defaults_match_command_usage(command, expected_mode):
    args = cli.build_parser().parse_args([command, "--backend", "ovrtx"])

    assert args.host == "render-host"
    assert (args.width, args.height) == (1280, 720)
    assert args.render_mode == expected_mode
    assert args.aovs == []
    assert args.aov_output_dir is None
    if command == "record":
        assert args.duration == 30.0


def test_parser_collects_repeatable_ovrtx_aovs(tmp_path: Path):
    output_dir = tmp_path / "aovs"
    args = cli.build_parser().parse_args(
        [
            "still",
            "--backend",
            "ovrtx",
            "--render-mode",
            "realtime",
            "--aov",
            "depth",
            "--aov",
            "normals",
            "--aov-output-dir",
            str(output_dir),
        ]
    )

    assert args.render_mode == "realtime"
    assert args.aovs == ["depth", "normals"]
    assert args.aov_output_dir == output_dir


@pytest.mark.parametrize(
    "arguments",
    (
        ["still", "--backend", "opengl", "--width", "0"],
        ["record", "--backend", "opengl", "--duration", "-1"],
        ["record", "--backend", "opengl", "--fps", "0"],
        ["benchmark", "--backend", "opengl", "--warmup", "-1"],
    ),
)
def test_parser_rejects_invalid_dimensions_and_timing(arguments):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(arguments)


def test_status_can_probe_one_backend_and_forward_host(monkeypatch):
    calls = []
    module = SimpleNamespace(
        backend_status=_recording_function(
            calls,
            "ovrtx",
            {"backend": "ovrtx", "available": True},
        )
    )
    monkeypatch.setattr(cli, "_module", lambda backend: module)
    args = cli.build_parser().parse_args(["status", "--backend", "ovrtx", "--host", "render-host"])

    result = cli.run_status(args)

    assert tuple(result) == ("ovrtx",)
    assert calls == [("ovrtx", ("render-host",), {})]


@pytest.mark.parametrize("backend", ("ovrtx", "warp-optix"))
def test_remote_setup_uses_remote_host_and_force(monkeypatch, backend):
    calls = []
    module = SimpleNamespace(setup_remote=_recording_function(calls, "setup"))
    monkeypatch.setattr(cli, "_module", lambda backend: module)
    args = cli.build_parser().parse_args(
        ["setup", "--backend", backend, "--host", "render-host", "--force"]
    )

    cli.run_setup(args)

    assert calls == [("setup", ("render-host",), {"force": True})]


@pytest.mark.parametrize(
    "arguments",
    (
        ["still", "--backend", "warp-optix", "--aov", "depth"],
        ["still", "--backend", "opengl", "--render-mode", "realtime"],
        ["still", "--backend", "opengl", "--samples", "8"],
        ["still", "--backend", "opengl", "--supersample", "2"],
        ["still", "--backend", "warp", "--host", "render-host"],
        ["still", "--backend", "warp-optix", "--samples", "8"],
        ["record", "--backend", "warp-optix", "--remote-warp"],
        ["record", "--backend", "opengl", "--keep-components"],
        [
            "record",
            "--backend",
            "all",
            "--aov",
            "depth",
            "--output",
            "comparison.mp4",
        ],
    ),
)
def test_cli_rejects_backend_options_that_would_be_ignored(arguments, capsys):
    assert cli.main(arguments) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_requires_aov_when_aov_output_directory_is_explicit(capsys):
    assert (
        cli.main(
            [
                "still",
                "--backend",
                "ovrtx",
                "--aov-output-dir",
                "outputs/aovs",
            ]
        )
        == 1
    )
    assert "--aov-output-dir requires" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "function_name", "expected_common"),
    (
        (
            "still",
            "render_still",
            lambda output: {
                "output_path": output,
                "width": 320,
                "height": 180,
                "time_s": 2.5,
                "samples": 17,
                "host": "render-host",
            },
        ),
        (
            "live",
            "render_live",
            lambda output: {
                "width": 320,
                "height": 180,
                "fps": 12,
                "duration": 1.5,
                "samples": 17,
                "host": "render-host",
            },
        ),
        (
            "record",
            "record_video",
            lambda output: {
                "output_path": output,
                "duration": 1.5,
                "fps": 12,
                "width": 320,
                "height": 180,
                "samples": 17,
                "host": "render-host",
            },
        ),
        (
            "benchmark",
            "benchmark",
            lambda output: {
                "frame_count": 5,
                "width": 320,
                "height": 180,
                "fps": 12,
                "warmup": 2,
                "samples": 17,
                "host": "render-host",
            },
        ),
    ),
)
def test_ovrtx_render_commands_forward_mode_and_aovs(
    monkeypatch,
    tmp_path: Path,
    command,
    function_name,
    expected_common,
):
    calls = []
    module = SimpleNamespace(**{function_name: _recording_function(calls, function_name)})
    monkeypatch.setattr(cli, "_module", lambda backend: module)
    primary_output = tmp_path / ("result.json" if command == "benchmark" else "result")
    aov_output_dir = tmp_path / "auxiliary"
    arguments = [
        command,
        "--backend",
        "ovrtx",
        "--width",
        "320",
        "--height",
        "180",
        "--samples",
        "17",
        "--host",
        "render-host",
        "--render-mode",
        "realtime",
        "--aov",
        "depth",
        "--aov",
        "albedo",
        "--aov-output-dir",
        str(aov_output_dir),
    ]
    if command == "still":
        arguments.extend(("--time", "2.5", "--output", str(primary_output)))
    elif command == "live":
        arguments.extend(("--fps", "12", "--duration", "1.5"))
    elif command == "record":
        arguments.extend(("--fps", "12", "--duration", "1.5", "--output", str(primary_output)))
    else:
        arguments.extend(
            (
                "--fps",
                "12",
                "--frames",
                "5",
                "--warmup",
                "2",
                "--output",
                str(primary_output),
            )
        )
    args = cli.build_parser().parse_args(arguments)

    if command == "still":
        cli.run_still(args)
    elif command == "live":
        cli.run_live(args)
    elif command == "record":
        cli.run_record(args)
    else:
        cli.run_benchmark(args)

    assert calls == [
        (
            function_name,
            (),
            {
                **expected_common(primary_output),
                "render_mode": "realtime",
                "aovs": ("depth", "albedo"),
                "aov_output_dir": aov_output_dir,
            },
        )
    ]


def test_benchmark_reports_total_failure_for_cli_exit(monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("renderer unavailable")

    monkeypatch.setattr(cli, "_module", lambda backend: SimpleNamespace(benchmark=fail))
    args = cli.build_parser().parse_args(["benchmark", "--backend", "opengl"])

    result = cli.run_benchmark(args)

    assert result["success"] is False
    assert result["partial"] is False
    assert result["failed_backends"] == ["opengl"]


def test_benchmark_keeps_partial_all_backend_results(monkeypatch):
    def module_for(backend):
        if backend == "ovrtx":
            return SimpleNamespace(
                benchmark=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline"))
            )
        return SimpleNamespace(benchmark=lambda **kwargs: {"backend": backend})

    monkeypatch.setattr(cli, "_module", module_for)
    args = cli.build_parser().parse_args(["benchmark", "--backend", "all"])

    result = cli.run_benchmark(args)

    assert result["success"] is True
    assert result["partial"] is True
    assert result["failed_backends"] == ["ovrtx"]
    assert tuple(result["results"]) == EXPECTED_BACKENDS
    assert result["results"]["warp-optix"] == {"backend": "warp-optix"}
