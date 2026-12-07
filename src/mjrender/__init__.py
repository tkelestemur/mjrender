"""Fast, zero-copy renderer integrations for MuJoCo Warp."""

from mjrender.registry import backend_names, load_backend

_ENGINE_EXPORTS = {
    "create_renderer",
    "destroy_renderer",
    "read_host",
    "render",
    "step_and_render",
    "to_dlpack",
}

__all__ = [
    "backend_names",
    "create_renderer",
    "destroy_renderer",
    "load_backend",
    "read_host",
    "render",
    "step_and_render",
    "to_dlpack",
]


def __getattr__(name: str):
    if name in _ENGINE_EXPORTS:
        from mjrender import engine

        return getattr(engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
