"""GPU-free regression: synthetic NVML output and local no-device namespaces."""
import copy
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import pytest
from c1c2_prototype import gpu_agent as gpu
from c1c2_prototype import gpu_namespace as ns
from c1c2_prototype.isolation import IsolationUnavailable
from c1c2_prototype.spec import ROOT

UUID='GPU-'+'00000000-0000-0000-0000-000000000007'


def xml(minor='7',memory='0 MiB',util='0 %',processes='',uuid=UUID):
    return ('<?xml version="1.0"?><nvidia_smi_log><gpu><product_name>NVIDIA H100 80GB HBM3</product_name>'
        f'<uuid>{uuid}</uuid><minor_number>{minor}</minor_number><fb_memory_usage><used>{memory}</used>'
        f'</fb_memory_usage><utilization><gpu_util>{util}</gpu_util></utilization><processes>{processes}'
        '</processes></gpu></nvidia_smi_log>')


def test_targeted_xml_mapping_retains_boundary_utilization_semantics():
    result=gpu.parse_resource_xml(xml(util='3 %'),UUID,'')
    assert result['device_minor']==7 and result['historical_utilization_percent']==3
    assert result['clear_context_and_memory']
    # Boundary sampling != phase-entry idle. The existing entry check still
    # requires exactly zero utilization, and is not loosened by this parser.


@pytest.mark.parametrize('change',[
    {'minor':'N/A'},{'minor':'-1'},{'memory':'N/A'},{'memory':'65 MiB'},
    {'util':'N/A'},{'util':'101 %'},{'uuid':'different'},
    {'processes':'<process_info><pid>12</pid><type>G</type></process_info>'},
    {'processes':'N/A'}])
def test_xml_unknown_or_occupied_never_becomes_clear(change):
    with pytest.raises(IsolationUnavailable):gpu.parse_resource_xml(xml(**change),UUID,'')


@pytest.mark.parametrize('raw',[None,'bad XML','<nvidia_smi_log/>',
    xml().replace('<processes></processes>',''),
    '<nvidia_smi_log><gpu/><gpu/></nvidia_smi_log>'])
def test_xml_missing_malformed_or_ambiguous_rejected(raw):
    with pytest.raises(IsolationUnavailable):gpu.parse_resource_xml(raw,UUID,'')


def test_csv_process_query_failure_or_nonempty_output_is_not_idle(tmp_path,monkeypatch):
    calls=[]
    def fake(argv,**kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0,stdout=xml() if '-x' in argv else 'unknown process',stderr='')
    monkeypatch.setattr(gpu.subprocess,'run',fake)
    out=tmp_path/'raw.json'
    with pytest.raises(IsolationUnavailable):gpu.resource_snapshot(UUID,out)
    assert len(calls)==2 and calls[0]==['nvidia-smi','-i',UUID,'-q','-x']
    assert all('minor_number' not in arg for argv in calls for arg in argv)
    assert json.loads(out.read_text())['records'][0]['stdout']==xml()


def test_resource_success_and_failed_query_retained_without_retry(tmp_path,monkeypatch):
    calls=[];failure=[False]
    def fake(argv,**kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=2 if failure[0] else 0,
            stdout=xml() if '-x' in argv else '',stderr='synthetic query error' if failure[0] else '')
    monkeypatch.setattr(gpu.subprocess,'run',fake)
    assert gpu.resource_snapshot(UUID,tmp_path/'good.json')['device_minor']==7
    failure[0]=True
    with pytest.raises(IsolationUnavailable):gpu.resource_snapshot(UUID,tmp_path/'failed.json')
    assert len(calls)==4 and json.loads((tmp_path/'failed.json').read_text())['records'][0]['returncode']==2


def legacy_caps():
    result=json.loads((ROOT/'tests/fixtures/bwrap_0_4_options.json').read_text())
    return result|{'binary':'/usr/bin/bwrap'}


def layout(tmp_path):
    paths={k:tmp_path/k for k in ('runtime','submission','public','data')}
    for p in paths.values():p.mkdir()
    (paths['runtime']/'bin').mkdir();(paths['runtime']/'bin/python').write_text('unit-only placeholder')
    (paths['submission']/'entry.py').write_text('class Candidate: pass\n')
    probe=tmp_path/'probe.py';probe.write_text('pass\n')
    return paths,probe


def plan(tmp_path,manifest=None,caps=None,**extra):
    paths,probe=layout(tmp_path)
    return ns.namespace_plan(manifest or {'bwrap_policy':ns.COMPAT,'candidate_scope':'known_reviewed_source_only'},
        paths['runtime'],paths['submission'],paths['public'],paths['data'],probe,
        capabilities=caps or legacy_caps(),**extra)


def test_legacy_argv_uses_env_i_and_records_unavailable_nested_userns_limit(tmp_path):
    p=plan(tmp_path);argv=p['argv']
    assert argv[1]=='-i' and '--clearenv' not in argv and '--disable-userns' not in argv
    assert all(flag in argv for flag in ['--unshare-user','--unshare-pid','--unshare-net','--cap-drop'])
    assert '--dev-bind' not in argv and '--share-net' not in argv and not p['gpu_validated']
    assert 'not disabled' in p['nested_user_namespaces'] and not p['receipt_created']


@pytest.mark.parametrize('manifest',[{}, {'bwrap_policy':ns.COMPAT},
    {'bwrap_policy':ns.COMPAT,'candidate_scope':'unknown_native'}, {'bwrap_policy':'unrecognized'}])
def test_legacy_requires_explicit_known_source_policy_no_silent_fallback(tmp_path,manifest):
    with pytest.raises(IsolationUnavailable):plan(tmp_path,manifest=manifest or {'bwrap_policy':ns.MODERN})


def test_missing_namespace_capability_refuses_before_launch(tmp_path):
    caps=legacy_caps();caps['options'].remove('--unshare-user')
    with pytest.raises(IsolationUnavailable):plan(tmp_path,caps=caps)


def test_modern_keeps_stricter_flags_and_missing_bwrap_fails_closed(tmp_path,monkeypatch):
    caps=legacy_caps();caps['options']+=['--disable-userns','--clearenv']
    argv=plan(tmp_path,manifest={'bwrap_policy':ns.MODERN},caps=caps)['argv']
    assert '--disable-userns' in argv and '--clearenv' in argv
    monkeypatch.setattr(ns.shutil,'which',lambda name:None)
    with pytest.raises(IsolationUnavailable):ns.bwrap_capabilities()


def test_capability_query_failure_does_not_assume_supported(monkeypatch):
    monkeypatch.setattr(ns.shutil,'which',lambda name:'/synthetic/bwrap')
    monkeypatch.setattr(ns.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stdout='',stderr='unavailable'))
    with pytest.raises(IsolationUnavailable):ns.bwrap_capabilities()


def test_runtime_symlink_needs_declared_base_and_mounts_both_original_prefixes(tmp_path):
    venv=tmp_path/'venv';base=tmp_path/'base'
    for path in [venv,base]:(path/'bin').mkdir(parents=True)
    (base/'bin/python').write_text('unit placeholder');(venv/'bin/python').symlink_to(base/'bin/python')
    with pytest.raises(IsolationUnavailable):ns.runtime_mounts({},venv)
    runtime,prefixes=ns.runtime_mounts({'runtime_base_prefix':str(base),'runtime_mounts':[str(base)]},venv)
    assert runtime==venv and prefixes==[venv,base]
    with pytest.raises(IsolationUnavailable):ns.runtime_mounts({'runtime_base_prefix':str(base),'runtime_mounts':[str(tmp_path)]},venv)


@pytest.mark.parametrize('path',['/','/home',str(ROOT),str(ROOT/'src')])
def test_broad_or_research_runtime_mounts_rejected(path):
    with pytest.raises(IsolationUnavailable):ns.runtime_mounts({},path)


def test_driver_mounts_require_explicit_elf_and_unambiguous_sonames(tmp_path):
    library=tmp_path/'libcuda.so.1';library.write_bytes(b'\x7fELFunit only')
    assert ns.driver_mounts([str(library)],True)==[(str(library),'/driver/libcuda.so.1')]
    with pytest.raises(IsolationUnavailable):ns.driver_mounts([],True)
    with pytest.raises(IsolationUnavailable):ns.driver_mounts([str(library),str(library)],True)
    invalid=tmp_path/'secret.txt';invalid.write_text('not a library')
    with pytest.raises(IsolationUnavailable):ns.driver_mounts([str(invalid)],True)
    library.write_text('not ELF')
    with pytest.raises(IsolationUnavailable):ns.driver_mounts([str(library)],True)


def test_cpu_layout_cannot_be_used_as_gpu_request_fallback(tmp_path):
    with pytest.raises(IsolationUnavailable):plan(tmp_path,gpu_uuid=UUID)


def test_static_gpu_plan_maps_only_the_explicit_three_nodes_without_querying_them(tmp_path):
    paths,probe=layout(tmp_path)
    library=tmp_path/'libcuda.so.1';library.write_bytes(b'\x7fELFunit only')
    manifest={'bwrap_policy':ns.COMPAT,'candidate_scope':'known_reviewed_source_only',
              'driver_libraries':[str(library)]}
    nodes=('/dev/nvidia7','/dev/nvidiactl','/dev/nvidia-uvm')
    result=ns.namespace_plan(manifest,paths['runtime'],paths['submission'],paths['public'],
        paths['data'],probe,gpu_uuid=UUID,device_nodes=nodes,capabilities=legacy_caps())
    argv=result['argv']
    assert [argv[i+1] for i,a in enumerate(argv) if a=='--dev-bind']==list(nodes)
    assert str(ROOT) not in argv and '--share-net' not in argv and not result['gpu_validated']
    assert result['driver_mounts']==[(str(library),'/driver/libcuda.so.1')]


@pytest.mark.parametrize('field',['submission','public','data'])
def test_full_research_checkout_cannot_be_a_worker_mount(tmp_path,field):
    paths,probe=layout(tmp_path);paths[field]=ROOT
    with pytest.raises(IsolationUnavailable):
        ns.namespace_plan({'bwrap_policy':ns.COMPAT,'candidate_scope':'known_reviewed_source_only'},
            paths['runtime'],paths['submission'],paths['public'],paths['data'],probe,capabilities=legacy_caps())


REAL=pytest.mark.skipif(os.environ.get('H100_PREFLIGHT_REAL_ISOLATION')!='1',
    reason='opt-in local CPU namespace, not remote bwrap 0.4/H100 validation')


@REAL
@pytest.mark.parametrize('argument_set',['modern','legacy_subset','observed_compat'])
def test_real_local_namespace_imports_without_cuda_or_gpu_nodes(tmp_path,argument_set):
    # Explicitly no GPU nodes, kernel launch, provider or Agent; imports only.
    paths={k:tmp_path/k for k in ('submission','public','data')}
    for path in paths.values():path.mkdir()
    package=paths['submission']/'reviewed';package.mkdir();(package/'__init__.py').write_text('')
    for name in ('triton_w4_candidate.py','triton_w4_kernel.py','int8_ops.py'):
        shutil.copyfile(ROOT/'src/c1c2_prototype'/name,package/name)
    source=(ROOT/'src/c1c2_prototype/spec.py').read_text()
    exception=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='UnsupportedBackend')
    (package/'spec.py').write_text(ast.get_source_segment(source,exception)+'\n')
    (paths['submission']/'entry.py').write_text('from reviewed.triton_w4_candidate import TritonW4 as Candidate\n')
    probe=tmp_path/'probe.py'
    probe.write_text('import os,json,torch,sys\n'
        'from pathlib import Path\n'
        'sys.path.insert(0,"/submission")\n'
        'import entry\n'
        'assert entry.Candidate.__name__=="TritonW4"\n'
        'assert "reviewed.triton_w4_kernel" not in sys.modules\n'
        'assert not torch.cuda.is_initialized()\n'
        'assert "SYNTHETIC_PARENT_CANARY" not in os.environ\n'
        'assert not any(n.startswith("nvidia") for n in os.listdir("/dev"))\n'
        'assert not Path('+repr(str(ROOT/'src/c1c2_prototype/oracle.py'))+').exists()\n'
        'assert not Path('+repr(str(tmp_path/'hidden-target-canary'))+').exists()\n'
        'print(json.dumps({"scope":"local CPU import only","cuda_initialized":torch.cuda.is_initialized(),'
        '"network_namespace":os.readlink("/proc/self/ns/net"),"gpu_receipt":False}))\n')
    (tmp_path/'hidden-target-canary').write_text('synthetic hidden data')
    caps=ns.bwrap_capabilities()
    if argument_set=='legacy_subset':caps=caps|{'options':legacy_caps()['options']}
    manifest={'bwrap_policy':ns.MODERN if argument_set=='modern' else ns.COMPAT,
              'candidate_scope':'known_reviewed_source_only','runtime_base_prefix':sys.base_prefix}
    p=ns.namespace_plan(manifest,sys.prefix,paths['submission'],paths['public'],paths['data'],probe,capabilities=caps)
    r=subprocess.run(p['argv'],capture_output=True,text=True,env={'PATH':os.defpath,'SYNTHETIC_PARENT_CANARY':'not a credential'})
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    assert result['network_namespace']!=os.readlink('/proc/self/ns/net')
    assert not result['cuda_initialized'] and result['gpu_receipt'] is False
    (tmp_path/'local_cpu_namespace.json').write_text(json.dumps({'plan':p,'result':result,
        'argument_set':argument_set,'local_cpu_only':True,
        'options_overridden_by_archive_for_subset_test':argument_set=='legacy_subset'},indent=2))
