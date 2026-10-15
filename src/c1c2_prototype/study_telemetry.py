"""Checks for the three maintained controls, not requirements for agent submissions."""
from pathlib import Path
from .spec import digest_bytes


def verify_compiled_evidence(record,directory):
    """Require retained, hash-matched PTX. Declarations alone are insufficient."""
    assert not record['diagnostics'].get('compiled_artifact_error')
    artifacts=[a for a in record['artifacts'] if a['role']=='compiled_kernel' and a['path'].endswith('.ptx')]
    assert artifacts
    for a in artifacts:
        path=(Path(directory)/Path(a['path']).name) if directory is not None else Path(a['path'])
        data=path.read_bytes()
        assert digest_bytes(data)==a['sha256']
        assert b's32.s8.s8.s32' in data,'Retained PTX has no signed INT8 MMA'

def verify_controlled_telemetry(record,candidate,calls):
    t=record['diagnostics']['candidate_telemetry'];trace=t['last_gemm']
    if candidate=='triton_w4':
        assert trace['operator']=='triton::packed_w4_dot' and not trace['fallback']
        assert trace['dot_A_dtype']==trace['dot_weight_dtype']=='int8' and trace['accumulator_dtype']=='int32'
        assert trace['global_weight_expansion'] is False and trace['global_D'] is False
        assert t['launch_calls']==calls and t['weight_global_intermediates']==[]
        assert any(a['role']=='compiled_kernel' and a['path'].endswith('.ptx') for a in record['artifacts'])
    else:
        assert candidate in ('int8_online','int8_expanded')
        assert trace['operator']=='aten::_int_mm' and trace['A_dtype']==trace['B_dtype']=='torch.int8' and trace['D_dtype']=='torch.int32'
        assert t['gemm_calls']==calls and t['reconstruction_calls']==(calls if candidate=='int8_online' else 1)
    assert trace['device'].startswith('cuda')
