"""One GPU window, complete A gate, frozen A/R/D tables, then one opening of C."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
import signal
import subprocess
import time

import numpy as np
from qkbench.harness.environment import environment
from qkbench.harness.gpu_state import inventory, idle
from qkbench.harness.sandbox import Session
from qkbench.harness.evaluate import stop_evaluation
from inputs import ROOT, STABILITY, generated, read_set, write_set
from policies import TASK
from mutants import run as mutant_outputs
from summarize_shadow import summarize


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False))


def error(response):
    if not response['ok']:
        return {k:response[k] for k in ('failure_category','failure_source','error')}
    if response.get('mutations'):
        return dict(failure_category='input_mutation',failure_source='candidate',
                    error=str(response['mutations']))
    return None


def replay_case(session,c,outputs,index):
    problems = []
    prep = error(session.prepare(c.weights,c.static_spec,measure=False))
    if prep:
        problems.append(prep)
    else:
        for j,inputs in enumerate(c.inputs):
            response,actual = session.call(inputs)
            problem = error(response)
            if actual is not None:
                outputs[f'{index}-{j}'] = actual
            if problem:
                problems.append(problem)
                break
    if not problems or not stop_evaluation(problems[-1]):
        release = error(session.release())
        if release:
            problems.append(release)
    return dict(error=problems[-1] if problems else None, errors=problems)


def replay_source(key, entry, suites, limit):
    file = ROOT/'sources'/f'{key}.py'
    assert hashlib.sha256(file.read_bytes()).hexdigest() == key
    with Session(file,'cuda',timeout=limit) as session:
        for label,cases in suites.items():
            folder = ROOT/'raw'/label/key
            folder.mkdir(parents=True,exist_ok=False)
            records,outputs = [],{}
            try:
                for i,c in enumerate(cases):
                    r = replay_case(session,c,outputs,i)
                    records.append(r)
                    if label=='A':
                        category = (r['error'] or {}).get('failure_category')
                        if not category:
                            checks = [TASK.check(outputs[f'{i}-{j}'],ref,c)
                                      for j,ref in enumerate(c.expected)]
                            category = next((x['failure_category'] for x in checks if not x['passed']), 'PASS')
                        expected = entry['cases'][c.name]
                        r.update(replay=category,historical=expected)
                        if category != expected:
                            raise RuntimeError(f'A reproduction mismatch {key}/{c.name}: {category} vs {expected}')
                    if r['error'] and stop_evaluation(r['error']):
                        raise RuntimeError(f"Cannot continue the worker: {r['error']}")
            finally:
                np.savez_compressed(folder/'outputs.npz',**outputs)
                write(folder/'cases.json',records)


def main():
    manifest = json.loads((ROOT/'manifest.json').read_text())
    commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if subprocess.check_output(['git','status','--porcelain']):
        raise RuntimeError('Replay requires a clean script commit')
    ledger = ROOT/'window.json'
    # Exclusive creation prevents accidental reruns, including a second C opening.
    with ledger.open('x') as f:
        json.dump(dict(started_utc=now()),f)
    start = time.monotonic()
    state = dict(started_utc=now(),script_commit=commit,phases=[],source_seconds={})
    def expired(signum,frame):
        raise TimeoutError('GPU window or cumulative 600s candidate budget reached')
    signal.signal(signal.SIGALRM,expired)
    try:
        gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
        devices = inventory(subprocess.check_output(['nvidia-smi','-q','-x'],text=True))
        selected = next(d for d in devices if d['gpu']==gpu)
        state['idle_at_start'] = selected
        if not idle(selected):
            raise RuntimeError(f'GPU is busy: {selected}')
        state['environment'] = environment('cuda')
        if 'H100' not in state['environment']['gpu']:
            raise RuntimeError('Expected H100')
        write(ledger,state)
        used = defaultdict(float)
        for phase,labels in [('A',['A']),('development',['R','D',*STABILITY[1:]]),('holdout',['C'])]:
            signal.setitimer(signal.ITIMER_REAL,max(.001,3580-(time.monotonic()-start)))
            if phase=='holdout':
                assert (ROOT/'development/policy.csv').is_file() and (ROOT/'development/stability.csv').is_file()
                with (ROOT/'C_opened.json').open('x') as f:
                    json.dump(dict(opened_utc=now(),script_commit=commit),f)
                cases = generated('C')
                write_set('C',cases)
                mutant_outputs('C',cases)
            suites = {label:read_set(label) for label in labels}
            record = dict(phase=phase,started_utc=now(),completed=[])
            state['phases'].append(record)
            for key,entry in manifest['sources'].items():
                limit = min(600-used[key],3580-(time.monotonic()-start))
                if limit<=0:
                    raise TimeoutError('Budget exhausted')
                state['current_source'] = key
                write(ledger,state)
                signal.setitimer(signal.ITIMER_REAL,limit)
                tick = time.monotonic()
                try:
                    replay_source(key,entry,suites,limit)
                finally:
                    used[key] += time.monotonic()-tick
                    state['source_seconds'][key] = used[key]
                    signal.setitimer(signal.ITIMER_REAL,max(.001,3580-(time.monotonic()-start)))
                record['completed'].append(key)
                print(phase,len(record['completed']),key[:12],flush=True)
            record['finished_utc'] = now()
            write(ledger,state)
            if phase=='development':
                summarize(['A',*labels],'development')
            elif phase=='holdout':
                summarize(['C'],'confirmation')
        state['completed'] = True
    except BaseException as exc:
        state['failure'] = str(exc)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        state.update(finished_utc=now(),elapsed_seconds=time.monotonic()-start)
        write(ledger,state)


if __name__ == '__main__':
    main()
