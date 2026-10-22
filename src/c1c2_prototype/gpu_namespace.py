"""Known-source namespace layout, shared with CPU-only import probes.

No device discovery or CUDA import. Compatibility mode is explicit and cannot
authorize unknown native code or produce an environment receipt.
"""
from pathlib import Path
import re
import shutil
import subprocess
from .isolation import IsolationUnavailable
from .spec import ROOT,digest_bytes

MODERN='modern-v1'
COMPAT='known-reviewed-compat-v1'


def bwrap_capabilities():
    binary=shutil.which('bwrap')
    if not binary:raise IsolationUnavailable('bubblewrap absent; no fallback')
    result={}
    for flag in ('--help','--version'):
        try:
            r=subprocess.run([binary,flag],capture_output=True,text=True,timeout=5,
                             env={'PATH':'/usr/bin:/bin'})
        except (OSError,subprocess.SubprocessError) as exc:
            raise IsolationUnavailable('bubblewrap capability query unavailable') from exc
        if r.returncode or len(r.stdout)>65536:raise IsolationUnavailable('bubblewrap capability query failed')
        result[flag]=r.stdout
    return {'binary':str(Path(binary).resolve()),'binary_sha256':digest_bytes(Path(binary).read_bytes()),
            'version':result['--version'].strip(),'help_sha256':digest_bytes(result['--help'].encode()),
            'options':sorted(set(re.findall(r'(?m)^\s+(--[a-z0-9-]+)\b',result['--help'])))}


def _runtime_directory(value):
    path=Path(value)
    if not path.is_absolute():raise IsolationUnavailable('absolute runtime prefix required')
    path=path.resolve()
    if not path.is_dir() or path in (Path('/'),Path('/home'),Path('/root'),Path.home()):
        raise IsolationUnavailable('unsafe runtime directory')
    if ROOT.is_relative_to(path) or path.is_relative_to(ROOT):
        raise IsolationUnavailable('runtime mount exposes research checkout')
    return path


def runtime_mounts(manifest,runtime):
    """Absolute interpreter symlinks must resolve inside declared read-only prefixes."""
    runtime=_runtime_directory(runtime)
    base=_runtime_directory(manifest.get('runtime_base_prefix',str(runtime)))
    python=runtime/'bin/python'
    if not python.is_file():raise IsolationUnavailable('runtime interpreter unavailable')
    resolved=python.resolve()
    if not any(resolved.is_relative_to(p) for p in (runtime,base)):
        raise IsolationUnavailable('interpreter symlink outside declared runtime closure')
    for name in manifest.get('runtime_mounts',[]):
        extra=_runtime_directory(name)
        if extra not in (runtime,base):raise IsolationUnavailable('unreviewed additional runtime mount')
    # Bind both at their original paths as well as /opt/runtime. This preserves
    # pyvenv.cfg home paths and inherited standard-library/site-packages paths.
    return runtime,list(dict.fromkeys((runtime,base)))


def driver_mounts(names,required):
    if required and not names:raise IsolationUnavailable('explicit driver library closure required')
    mounts=[];seen=set()
    for name in names:
        path=Path(name)
        if (not path.is_absolute() or not path.is_file()
            or not re.fullmatch(r'lib(?:cuda|nvidia-[a-zA-Z0-9_-]+)\.so(?:\.\d+)*',path.name)):
            raise IsolationUnavailable('invalid driver library path')
        with path.open('rb') as source:
            if source.read(4)!=b'\x7fELF':raise IsolationUnavailable('driver library is not ELF')
        if path.name in seen:raise IsolationUnavailable('ambiguous duplicate driver library soname')
        seen.add(path.name);mounts.append((str(path.resolve()),'/driver/'+path.name))
    if required and 'libcuda.so.1' not in seen:raise IsolationUnavailable('libcuda.so.1 mount required')
    return mounts


def namespace_plan(manifest,runtime,submission,public,data,bootstrap,*,gpu_uuid=None,
                   device_nodes=(),capabilities=None):
    """Construct a layout; empty device_nodes is a CPU probe, never a GPU fallback.

    GPU dispatch always validates and supplies the three actual nodes in
    gpu_agent.namespace_command. Tests may supply archived option metadata to
    exercise the 0.4-compatible argv on a newer local binary; that is not a run
    of the remote binary or H100 validation.
    """
    caps=capabilities if capabilities is not None else bwrap_capabilities()
    options=set(caps['options']);policy=manifest.get('bwrap_policy',MODERN)
    if policy not in (MODERN,COMPAT):raise IsolationUnavailable('unknown namespace policy')
    if policy==COMPAT and manifest.get('candidate_scope')!='known_reviewed_source_only':
        raise IsolationUnavailable('compatibility mode is known-reviewed-source only')
    required={'--unshare-all','--unshare-user','--unshare-pid','--unshare-net','--die-with-parent',
              '--new-session','--cap-drop','--ro-bind','--bind','--proc','--dev','--tmpfs',
              '--dir','--symlink','--setenv','--chdir'}
    if device_nodes:required.add('--dev-bind')
    if policy==MODERN:required|={'--disable-userns','--clearenv'}
    if not required<=options:raise IsolationUnavailable('required bubblewrap options unavailable; no fallback')
    if device_nodes:
        if (len(device_nodes)!=3 or not re.fullmatch(r'/dev/nvidia[0-9]+',device_nodes[0])
            or tuple(device_nodes[1:])!=('/dev/nvidiactl','/dev/nvidia-uvm') or not gpu_uuid):
            raise IsolationUnavailable('one explicit physical GPU and control/UVM nodes required')
    elif gpu_uuid is not None:raise IsolationUnavailable('GPU request cannot use a CPU-only layout')
    runtime,prefixes=runtime_mounts(manifest,runtime)
    libraries=driver_mounts(manifest.get('driver_libraries',[]),bool(device_nodes))
    env_binary=shutil.which('env')
    if not env_binary:raise IsolationUnavailable('clean environment launcher unavailable')
    # env -i is outside bwrap, so legacy mode does not depend on --clearenv or
    # callers remembering to sanitize their own environment. Worker also uses
    # a clean environment and close_fds=True (no GPU FD passthrough).
    args=[str(Path(env_binary).resolve()),'-i',caps['binary'],'--unshare-all','--unshare-user',
          '--unshare-pid','--unshare-net','--die-with-parent','--new-session','--cap-drop','ALL']
    if '--disable-userns' in options:args+=['--disable-userns']
    args+=['--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64',
           '--ro-bind',str(runtime),'/opt/runtime']
    for path in prefixes:args+=['--ro-bind',str(path),str(path)]
    for value,target in ((submission,'/submission'),(public,'/public'),(bootstrap,'/bootstrap.py')):
        path=Path(value).resolve()
        if target=='/bootstrap.py':
            if not path.is_file():raise IsolationUnavailable('worker bootstrap file missing')
        elif (not path.is_dir() or path in (Path('/'),Path('/home'),Path.home())
              or path==ROOT or ROOT.is_relative_to(path)):
            raise IsolationUnavailable('unsafe submission/public mount')
        args+=['--ro-bind',str(path),target]
    data=Path(data).resolve()
    if (not data.is_dir() or data in (Path('/'),Path('/home'),Path.home())
        or data==ROOT or ROOT.is_relative_to(data)):
        raise IsolationUnavailable('unsafe inputs-only data directory')
    args+=['--bind',str(data),'/data','--proc','/proc','--dev','/dev',
           '--tmpfs','/tmp','--dir','/driver']
    for path in device_nodes:args+=['--dev-bind',path,path]
    for source,target in libraries:args+=['--ro-bind',source,target]
    if '--clearenv' in options:args+=['--clearenv']
    for key,value in {'PATH':'/opt/runtime/bin:/usr/bin','HOME':'/tmp','LD_LIBRARY_PATH':'/driver',
                      'CUDA_VISIBLE_DEVICES':gpu_uuid or '', 'PYTHONDONTWRITEBYTECODE':'1',
                      'TRITON_CACHE_DIR':'/tmp/triton-cache','TORCH_EXTENSIONS_DIR':'/tmp/torch-extensions',
                      'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}.items():
        args+=['--setenv',key,value]
    args+=['--chdir','/submission','--','/opt/runtime/bin/python','-I','/bootstrap.py']
    return {'argv':args,'policy':policy,'capabilities':caps,'runtime_prefixes':[str(p) for p in prefixes],
            'driver_mounts':libraries,'device_nodes':list(device_nodes),
            'environment_clearance':'host env -i; bwrap --clearenv additionally when supported',
            'nested_user_namespaces':'disabled by bwrap' if '--disable-userns' in options else
                'not disabled by legacy bwrap; no unknown-native execution approval',
            'gpu_validated':False,'receipt_created':False}
