"""Content-addressed multi-file submissions. Never import during inspection."""
import importlib.metadata
import json
import os
from pathlib import Path
import re
import stat
import sys
from .spec import digest_bytes, digest_json
from .results import write_json


def _files(directory):
    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('submission must be a real directory')
    result = {}
    for current, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(current)/name
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode) or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise ValueError('symlink/special submission entry rejected')
            if stat.S_ISREG(mode):
                relative = path.relative_to(root).as_posix()
                if path.stat().st_size > 2**20:
                    raise ValueError('submission file exceeds CPU pilot limit')
                result[relative] = digest_bytes(path.read_bytes())
    if len(result) > 128 or sum((root/p).stat().st_size for p in result) > 8*2**20:
        raise ValueError('submission exceeds CPU pilot limits')
    return dict(sorted(result.items()))


def identity(directory, entrypoint, dependencies=None, compile_config=None):
    if not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*', entrypoint):
        raise ValueError('entrypoint must be module:Class inside submission')
    files = _files(directory)
    module = entrypoint.split(':')[0].replace('.', '/')
    if module+'.py' not in files and module+'/__init__.py' not in files:
        raise ValueError('entrypoint is not contained in submission')
    deps = dependencies or {}
    if not isinstance(deps, dict) or set(deps)-{'numpy','torch'}:
        raise ValueError('only explicitly recorded existing numpy/torch dependencies are permitted')
    for key, version in deps.items():
        if version != importlib.metadata.version(key):
            raise ValueError('declared dependency does not match trusted installed environment')
    description = {'version':'submission-v2', 'files':files, 'entrypoint':entrypoint,
                   'dependencies':deps, 'compile_config':compile_config or {}}
    return dict(description, sha256=digest_json(description))


def snapshot(directory, destination, entrypoint, dependencies=None, compile_config=None):
    before = identity(directory, entrypoint, dependencies, compile_config)
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    try:
        for relative in before['files']:
            target = dest/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            # Recheck source and copied contents; unsafe concurrent changes reject.
            source = Path(directory)/relative
            if source.is_symlink():
                raise ValueError('submission changed during copy')
            target.write_bytes(source.read_bytes())
        if identity(directory,entrypoint,dependencies,compile_config)!=before or identity(dest,entrypoint,dependencies,compile_config)!=before:
            raise ValueError('submission changed during snapshot')
        for path in sorted(dest.rglob('*'), reverse=True):
            path.chmod(0o555 if path.is_dir() else 0o444)
        dest.chmod(0o555)
    except Exception:
        # Partial directories remain evidence; never execute them.
        raise
    return before


def verify_snapshot(directory, manifest):
    current = identity(directory, manifest['entrypoint'], manifest['dependencies'], manifest['compile_config'])
    if current != manifest:
        raise ValueError('submission snapshot identity mismatch')


def runtime_identity():
    """Trusted CPU runtime record, not a claim of a hermetic software supply chain."""
    packages = {}
    for name in ['numpy','torch']:
        try:
            dist = importlib.metadata.distribution(name)
            packages[name] = {'version':dist.version, 'location':str(dist.locate_file('')),
                              'metadata_sha256':digest_bytes((dist.read_text('METADATA') or '').encode())}
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    executable = Path(sys.executable).resolve()
    cfg = Path(sys.prefix)/'pyvenv.cfg'
    record = {'version':'cpu-runtime-v1','executable':str(executable),
              'executable_sha256':digest_bytes(executable.read_bytes()), 'prefix':sys.prefix,
              'python':sys.version, 'packages':packages,
              'venv_config':cfg.read_text() if cfg.exists() else None,
              'sys_path':list(sys.path), 'gpu':'not_executed'}
    import shutil
    record['boundary_tools']={name:({'sha256':digest_bytes(Path(path).read_bytes()),'path':path} if (path:=shutil.which(name)) else None)
                              for name in ('bwrap','prlimit')}
    from .environment import inspect_environment
    record['import_provenance']=inspect_environment()
    return dict(record, sha256=digest_json(record))


def evaluator_identity():
    from .results import source_hash
    from .spec import ROOT
    return digest_json({'package':source_hash(), 'public_api':digest_bytes((ROOT/'pilot/api.py').read_bytes()),
                        'public_protocol':digest_bytes((ROOT/'pilot/protocol.json').read_bytes()),
                        'measurement_proposal':digest_bytes((ROOT/'configs/agent_measurement_m6.json').read_bytes())})


def compiled_inventory(directory):
    """Untrusted bytes retained, never proof of actual compilation/loading/execution."""
    return {'files':_files(directory), 'status':'retained_only',
            'execution_proof':'not_established; candidate artifacts are untrusted'}
