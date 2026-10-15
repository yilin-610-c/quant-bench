"""Read-only Python import provenance. Does not initialize CUDA or install packages."""
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys


def inspect_environment():
    packages = {}
    for name in ("numpy", "torch", "triton", "pytest"):
        try:
            spec = importlib.util.find_spec(name)
            module = sys.modules.get(name)
            packages[name] = {
                "origin": str(getattr(module, "__file__", None) or (spec.origin if spec else None)),
                "version": getattr(module, "__version__", None) or importlib.metadata.version(name),
                "loaded": module is not None,
                "status": "observed" if spec else "not_installed",
            }
        except (ImportError, ValueError, importlib.metadata.PackageNotFoundError):
            packages[name] = {"origin": None, "version": None, "loaded": False, "status": "not_installed"}
    cfg = Path(sys.prefix) / "pyvenv.cfg"
    settings = {}
    if cfg.is_file():
        for line in cfg.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep:
                settings[key.strip()] = value.strip()
    return {"executable": sys.executable, "prefix": sys.prefix, "base_prefix": sys.base_prefix,
            "sys_path": list(sys.path), "pyvenv_config": settings,
            "inherits_system_site_packages": settings.get("include-system-site-packages", "false").lower() == "true",
            "packages": packages, "scope": "Python metadata/import locations only; no CUDA operations"}


def same_gpu_uuid(actual, requested):
    """NVML prefixes UUIDs with GPU-; Torch may return the same bare UUID."""
    from uuid import UUID
    def normalized(value):
        if not isinstance(value,str):raise ValueError('GPU UUID must be a string')
        return UUID(value[4:] if value.startswith('GPU-') else value)
    try:return normalized(actual)==normalized(requested)
    except (ValueError,AttributeError):return False


if __name__ == "__main__":
    print(json.dumps(inspect_environment(), indent=2))
