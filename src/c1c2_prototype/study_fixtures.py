"""M4 performance fixtures: full exact reference, explicitly sampled scalar oracle."""
import json
from pathlib import Path
import numpy as np
from . import reference, oracle
from .fixtures import random_pair, save_fixture, validate_fixture
from .spec import Weight, ROOT, POLICY, digest_bytes, digest_json, buffer_hash
from .results import source_hash, write_json


def profile(path=None):
    return json.loads((ROOT/'configs/measurement_study_m4.json' if path is None else Path(path)).read_text())


def select_weight(w, channels):
    return Weight(*(np.ascontiguousarray(v[channels]) for v in w.arrays().values()))


def chunked_target(fixture, chunk=256):
    """No change to reference arithmetic; all channels checked in bounded chunks."""
    validate_fixture(fixture)
    inputs=fixture.calls[0]
    m=inputs['A' if fixture.task=='C1' else 'X'].shape[0]
    target=np.empty((m,fixture.weight.n),np.float32)
    for start in range(0,fixture.weight.n,chunk):
        stop=min(start+chunk,fixture.weight.n)
        target[:,start:stop]=reference.evaluate(fixture.task,select_weight(fixture.weight,slice(start,stop)),inputs)
    return target


def sampled_verification(fixture, target, row_count=8, channel_count=16):
    inputs=fixture.calls[0];m=target.shape[0]
    rows=np.unique(np.linspace(0,m-1,min(m,row_count),dtype=int))
    cols=np.unique(np.linspace(0,fixture.weight.n-1,min(fixture.weight.n,channel_count),dtype=int))
    sampled_inputs={k:np.ascontiguousarray(v[rows]) for k,v in inputs.items()}
    w=select_weight(fixture.weight,cols)
    np.testing.assert_array_equal(reference.reconstruct(w),oracle.reconstruction_scalar(w))
    if fixture.task=='C2':
        ar,sr=reference.quantize(sampled_inputs['X']);ao,so=oracle.quantize_scalar(sampled_inputs['X'])
        np.testing.assert_array_equal(ar,ao)
        np.testing.assert_array_equal(sr.view(np.uint32),so.view(np.uint32))
    independent=oracle.evaluate(fixture.task,w,sampled_inputs)
    np.testing.assert_array_equal(target[np.ix_(rows,cols)],independent)
    return {'id':'full_reference_plus_sampled_scalar_oracle','rows':rows.tolist(),'channels':cols.tolist(),
            'full_K':fixture.weight.k,'independent_output_elements':int(independent.size),
            'full_output_reference':True,'full_output_independent_oracle':False,
            'sampled_reconstruction_and_C2_quantizer_exact':True}


def prepare_dataset(output, config=None):
    config=profile() if config is None else config
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    index={'profile':config,'profile_sha256':digest_json(config),'policy_sha256':digest_json(POLICY),
           'source_sha256':source_hash(),'recipe':'m4-existing-PCG64-random-pair-v1','cases':[]}
    for shape in config['shapes']:
        c1,c2=random_pair(tuple(shape),config['seed'])
        # Paired targets are checked through both reference entrypoints, not inferred from candidate Y.
        target=chunked_target(c2,config['reference_channel_chunk'])
        np.testing.assert_array_equal(target,chunked_target(c1,config['reference_channel_chunk']))
        for f in [c1,c2]:
            assurance=sampled_verification(f,target,config['oracle_rows'],config['oracle_channels'])
            filename=f.name+'.npz';save_fixture(output/filename,f,[target])
            index['cases'].append({'name':f.name,'task':f.task,'path':filename,
                'sha256':digest_bytes((output/filename).read_bytes()),'axes':dict(zip(['M','N','K'],shape)),
                'pair_id':f.pair_id,'seed':f.seed,'calls':1,'assurance':assurance,
                'weight_sha256':digest_json({k:buffer_hash(v) for k,v in f.weight.arrays().items()})})
            write_json(output/'index.json',index)
            print('prepared',f.name,flush=True)
    return index
