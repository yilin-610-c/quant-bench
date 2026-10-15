"""Offline sm_90 compilation only; no CUDA context or device execution."""
import argparse,json,os,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['TRITON_CACHE_DIR']=str((a.output/'cache').resolve())
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from c1c2_prototype.triton_w4_kernel import packed_w4_dot
    from c1c2_prototype.triton_w4_candidate import CONFIG
    records=[]
    for diagnostic in [False,True]:
        directory=a.output/('diagnostic' if diagnostic else 'normal');directory.mkdir()
        signature={name:ty for name,ty in zip(['qW','b','z','sW','A','sA','Y','D'],
            ['*u8','*u8','*u8','*fp32','*i8','*fp32','*fp32','*i32' if diagnostic else '*fp32'])}
        source=ASTSource(packed_w4_dot,signature,constexprs={'M':17,'N':33,'K':384,'WRITE_D':diagnostic,'BM':16,'BN':32,'BK':128})
        start=time.monotonic();k=triton.compile(source,target=GPUTarget('cuda',90,32),
            options={key:CONFIG[key] for key in ['num_warps','num_stages','enable_fp_fusion']})
        for kind,value in k.asm.items():
            (directory/('kernel.'+kind)).write_bytes(value if isinstance(value,bytes) else str(value).encode())
        records.append({'diagnostic_D':diagnostic,'wall_seconds':time.monotonic()-start,'kernel_hash':str(k.hash),
                        'INT8_MMA_PTX':any('s32.s8.s8.s32' in line for line in k.asm['ptx'].splitlines())})
    (a.output/'summary.json').write_text(json.dumps({'scope':'offline compile only; NOT H100 execution evidence',
        'triton_version':triton.__version__,'target':'sm_90','records':records},indent=2))
    print(json.dumps(records),flush=True)

if __name__=='__main__':main()
