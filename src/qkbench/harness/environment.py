"""Public run metadata, without host paths or GPU identifiers."""
import importlib.metadata
import json
from pathlib import Path
import subprocess
import torch

ROOT = Path(__file__).resolve().parents[3]


def environment(device):
    versions = {}
    for name in ('torch', 'triton', 'numpy', 'ml_dtypes'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    info = {'commit': git('rev-parse', 'HEAD'), 'dirty': bool(git('status', '--porcelain')),
            'device': device, 'gpu': None, 'driver': None, 'versions': versions, 'device_profile': None}
    if str(device).startswith('cuda'):
        props = torch.cuda.get_device_properties(device)
        info['gpu'] = props.name
        info['l2_bytes'] = props.L2_cache_size
        try:
            info['driver'] = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True, timeout=5).splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            pass
        profiles = json.loads(Path(__file__).with_name('devices.json').read_text())
        info['device_profile'] = profiles.get(props.name)
    return info
