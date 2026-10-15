"""Local bubblewrap CPU boundary; fail closed, never a plain subprocess fallback."""
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from .spec import PACKAGE, ROOT, digest_bytes, digest_json


class ProtocolError(RuntimeError):pass
class IsolationUnavailable(RuntimeError):pass


def command(runtime,submission,public,data,bootstrap):
    bwrap=shutil.which('bwrap')
    if not bwrap:raise IsolationUnavailable('bubblewrap unavailable; no fallback')
    runtime=Path(runtime).resolve()
    if not (runtime/'bin/python').exists():raise IsolationUnavailable('explicit runtime lacks Python')
    args=[bwrap,'--unshare-all','--unshare-user','--disable-userns','--die-with-parent','--new-session',
          '--cap-drop','ALL','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib',
          '--symlink','usr/lib64','/lib64','--ro-bind',str(runtime),'/opt/runtime',
          '--ro-bind',str(Path(submission).resolve()),'/submission',
          '--ro-bind',str(Path(public).resolve()),'/public',
          '--ro-bind',str(Path(bootstrap).resolve()),'/bootstrap.py',
          '--bind',str(Path(data).resolve()),'/data', '--proc','/proc','--dev','/dev',
          '--tmpfs','/tmp','--chdir','/submission','--clearenv']
    for key,value in {'PATH':'/opt/runtime/bin:/usr/bin','HOME':'/tmp',
                      'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                      'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':''}.items():
        args+=['--setenv',key,value]
    return args+['--','/opt/runtime/bin/python','-I','/bootstrap.py']


class Worker:
    def __init__(self,args,log,timeout=15,*,pass_fds=()):
        self.started=time.monotonic();self.deadline=self.started+timeout
        self.args=args;self.log=Path(log);self.total_log_bytes=0
        # resource limits apply to this process tree only; no host/global changes.
        launcher=shutil.which('prlimit')
        if not launcher:raise IsolationUnavailable('prlimit unavailable')
        self.process=subprocess.Popen([launcher,'--cpu=30','--fsize=67108864','--nofile=128','--']+args,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            env={'PATH':os.defpath},start_new_session=True,bufsize=0,pass_fds=tuple(pass_fds))
        self.reader=threading.Thread(target=self._logs,daemon=True);self.reader.start()
        self.pending=bytearray()

    def _logs(self):
        kept=0
        with self.log.open('wb') as stream:
            while True:
                raw=self.process.stderr.read(8192)
                if not raw:break
                self.total_log_bytes+=len(raw)
                stream.write(raw[:max(0,65536-kept)]);kept=min(65536,kept+len(raw))

    def send(self,value):
        raw=json.dumps(value,allow_nan=False).encode()
        if len(raw)>2**20:raise ProtocolError('command too large')
        try:self.process.stdin.write(struct.pack('!I',len(raw))+raw);self.process.stdin.flush()
        except (OSError,BrokenPipeError) as exc:raise ProtocolError('worker pipe closed') from exc

    def _read(self,n):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout,selectors.EVENT_READ)
            while len(self.pending)<n:
                remaining=self.deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('CPU worker deadline')
                if not selector.select(remaining):raise TimeoutError('CPU worker deadline')
                raw=os.read(self.process.stdout.fileno(),min(65536,n-len(self.pending)))
                if not raw:raise ProtocolError('truncated or missing response')
                self.pending.extend(raw)
        value=bytes(self.pending[:n]);del self.pending[:n];return value

    def receive(self,token,status=None):
        size=struct.unpack('!I',self._read(4))[0]
        if size>16384:raise ProtocolError('response length exceeds trusted bound')
        try:result=json.loads(self._read(size))
        except (ValueError,UnicodeError,RecursionError) as exc:raise ProtocolError('malformed response') from exc
        if not isinstance(result,dict) or result.get('token')!=token:
            raise ProtocolError('response identity mismatch')
        if status and result.get('status')!=status:raise ProtocolError('unexpected worker status')
        return result

    def close(self):
        timed_out=False
        descendants=[];pending=[self.process.pid]
        while pending:
            parent=pending.pop()
            try:children=[int(v) for v in Path(f'/proc/{parent}/task/{parent}/children').read_text().split()]
            except OSError:children=[]
            descendants.extend(children);pending.extend(children)
        try:
            self.process.stdin.close()
            self.process.wait(timeout=max(.05,self.deadline-time.monotonic()))
        except subprocess.TimeoutExpired:timed_out=True
        finally:
            # Bubblewrap PID namespace init exit kills descendants; also kill outer group.
            if timed_out:
                try:os.killpg(self.process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            self.process.wait();self.reader.join(timeout=2)
        # Namespace helpers can finish just after the outer launcher is reaped.
        # Observe their disappearance within a bounded cleanup window, never infer
        # it from returncode. Do not signal individual/reparented PIDs.
        cleanup_deadline=time.monotonic()+.5;cleanup=[]
        while True:
            live=[]
            for pid in descendants:
                try:
                    status=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[0]
                    if status!='Z':live.append(pid)
                except OSError:pass
            cleanup.append({'monotonic':time.monotonic(),'live_pids':live})
            if not live or time.monotonic()>=cleanup_deadline:break
            time.sleep(.01)
        # Never block indefinitely on a descendant holding the output pipe open.
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout,selectors.EVENT_READ)
            pipe_readable=bool(selector.select(.05))
            trailing=os.read(self.process.stdout.fileno(),1) if pipe_readable else b''
        return {'returncode':self.process.returncode,'timeout':timed_out,
                'wall_seconds':time.monotonic()-self.started,'log_bytes_seen':self.total_log_bytes,
                'log_bytes_retained':self.log.stat().st_size,'unexpected_trailing_data':bool(trailing),
                'output_pipe_closed':pipe_readable and not trailing,
                'cleanup_observations':cleanup,
                'descendants_observed_before_cleanup':descendants,'live_observed_descendants_after_cleanup':live,
                'pid_namespace_cleanup':'bubblewrap namespace lifetime', 'host_group_kill_attempted':timed_out}


def probe(output,runtime=None):
    """Real CPU namespace check; a failed capability probe never authorizes fallback."""
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    public=out/'public';public.mkdir();submission=out/'submission';submission.mkdir();data=out/'data';data.mkdir()
    script=out/'probe.py'
    script.write_text('''import json,os,pathlib,socket,sys
import numpy,torch
checks={"home_hidden":not pathlib.Path("/home").exists(),"no_gpu_nodes":not list(pathlib.Path("/dev").glob("nvidia*")),"research_import_blocked":False,"network_blocked":False,"parent_env_absent":"M6_PARENT_SENTINEL" not in os.environ,"pid_isolated":os.getpid()<32}
try:import c1c2_prototype
except ImportError:checks["research_import_blocked"]=True
s=socket.socket();s.settimeout(.2)
try:s.connect(("192.0.2.1",443))
except OSError:checks["network_blocked"]=True
print(json.dumps({"checks":checks,"status":"pass" if all(checks.values()) else "fail","numpy":numpy.__version__,"torch":torch.__version__,"interfaces":os.listdir("/sys/class/net") if pathlib.Path("/sys/class/net").exists() else None}))
''')
    args=command(runtime or sys.prefix,submission,public,data,script)
    run=subprocess.run(args,capture_output=True,timeout=30,env={'PATH':os.defpath,'M6_PARENT_SENTINEL':'not-a-key'})
    (out/'stdout.log').write_bytes(run.stdout);(out/'stderr.log').write_bytes(run.stderr)
    try:value=json.loads(run.stdout) if run.returncode==0 else {}
    except ValueError:value={}
    value.update(version='cpu-isolation-v1',scope='local-bubblewrap-cpu',returncode=run.returncode,
                 argv=args,status=value.get('status','blocked'))
    (out/'receipt.json').write_text(json.dumps(value,indent=2))
    return value
