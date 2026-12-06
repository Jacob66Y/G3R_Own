"""G3R: 3D scene generation and reconstruction library.

Subpackages are loaded lazily so ``import g3r`` does not import PyTorch or
initialize CUDA until a tensor-dependent submodule is accessed.
"""
import importlib

__version__ = "0.1.0"

__submodules__ = (
    # Data & preprocessing
    "conditions",
    "data",
    "datasets",
    "features",
    "geometry",
    "preparation",
    # Core 3D backbone
    "models",
    "modules",
    "pipelines",
    "renderers",
    "representations",
    "utils",
    # Training, inference, evaluation & visualization
    "experiments",
    "trainers",
    "training",
    "inference",
    "evaluation",
    "visualization",
    "demo",
    # Infrastructure
    "cli",
    "resources",
    "storage",
    "research",
)

__all__ = ["__version__", *__submodules__]


def __getattr__(name: str):
    if name in __submodules__:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
