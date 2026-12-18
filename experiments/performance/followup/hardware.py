"""Cold-cache task rooflines and clearly separated implementation hypotheses.

No warm-cache HBM scores. No timing/selection logic, no generated submissions.
All rates in SI units unless marked; all times in microseconds.
"""
import csv
import json
import math
from pathlib import Path
from collections import defaultdict
from statistics import geometric_mean as gm, mean

HERE = Path(__file__).resolve().parent
W = HERE.parent
A = W / "baseline-audit"
E = W / "performance-p0/final"
OLD = W / "performance-analysis"
DEVICE = json.loads((HERE / "device.json").read_text())
assert DEVICE["count"] and len(DEVICE["models"]) == 1
GPU = DEVICE["models"][0]
assert GPU["sm"] == 132 and (GPU["major"],GPU["minor"]) == (9,0)
assert GPU["clock_khz"] == 1980000
SM = GPU["sm"]
CYCLES = GPU["clock_khz"]*1000
PROFILE = json.loads((OLD/"devices.json").read_text())[GPU["name"]]
HBM = PROFILE["bandwidth_bytes_s"]
DENSE = PROFILE["dense_int8_ops_s"]
assert HBM == 3.35e12 and DENSE == 1979e12
assert abs(GPU['memory_clock_khz'] * 1000 * 2 * GPU['bus_bits'] / 8 / HBM - 1) < .002
FREQ_DENSE = DENSE * (CYCLES / 2e9)  # SOLAR H100 configuration frequency sensitivity only
PEAK_FP32 = 67e12

def data(path):
    with path.open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))

def write(name,rows):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as fp:
        writer = csv.DictWriter(fp, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def us(work, rate):
    assert rate > 0 and work >= 0
    return work * 1e6 / rate

def sol(k,b,t):
    """Equation 3. Reject inconsistent times instead of clipping scores."""
    if not (0 < t <= k and b > t and math.isfinite(b + k + t)):
        raise ValueError(("check assumptions",k,b,t))
    return (b-t)/((b-t)+(k-t))

def ideal(task, dims):
    m = dims["M"]
    assert m > 0
    if task == "T1":
        k,n=dims["K"],dims["N"]
        assert k>0 and n>0 and k%128==0 and n%64==0
        read=m*k + n*k//2 + 2*n*(k//128) + 2*(m+n)
        out=2*m*n
        # Common fused task. A single dense product; register unpack is ideal.
        dense_ops=2*m*n*k
        dot=us(dense_ops,DENSE)
        io=us(read+out,HBM)
        # Separate sensitivities. Once per logical weight INT32 MAD and two FP32
        # multiplications per output. Vector unpack may use a different sequence.
        decode=us(n*k,SM*CYCLES*64)
        scale=us(2*m*n,SM*CYCLES*128)
        proxy=max(dot,io,decode,scale)
        # The tensor core has an M=16 MMA instruction for this specific upstream path.
        rounded_m=math.ceil(m/16)*16
        pad=us(2*rounded_m*n*k,FREQ_DENSE)
        floor=max(dot,io)
        return dict(read_bytes=read,write_bytes=out,logical_bytes=read+out,
                    dense_ops=dense_ops,io_us=io,dot_us=dot,
                    decode_mad_proxy_us=decode,scale_proxy_us=scale,
                    exp_recip_proxy_us=None,max_proxy_us=None,conversion_proxy_us=None,
                    all_sm_proxy_us=proxy,one_row_cta_proxy_us=None,
                    mma_m16_clock_proxy_us=max(io,pad,decode,scale),
                    cold_ideal_us=floor,dominant='dense dot' if dot>io else 'HBM',
                    critical_m=math.ceil((n*k//2+2*n*(k//128)+2*n)/(2*n*k*HBM/DENSE-(k+2+2*n)))
                               if 2*n*k*HBM/DENSE>k+2+2*n else None,
                    split_source_extra_bytes=None)
    if task!='T2':
        raise ValueError('This analysis is limited to T1 and T2.')
    width=dims['I']
    assert width>0
    elems=m*width
    read=4*elems
    out=elems+2*m
    io=us(read+out,HBM)
    # Conditional throughput model for a scalar fast SiLU path, not universal
    # instruction counts. No addition of potentially overlapping ceilings.
    rates=[(2*elems+m,16),(m*(width-1),64),(4*elems+m,16)]
    def proxies(active):
        return [us(count,active*CYCLES*per_cycle) for count,per_cycle in rates]
    special,compare,convert=proxies(SM)
    full=max(io,special,compare,convert)
    row=max(io,*proxies(min(m,SM)))
    # No hard lower bound implied for HBM writes, conversion or SFU mapping.
    # 2 extra source-level FP16 reads and 1 extra FP16 write in upstream code.
    return dict(read_bytes=read,write_bytes=out,logical_bytes=read+out,
                dense_ops=None,io_us=io,dot_us=None,
                decode_mad_proxy_us=None,scale_proxy_us=None,
                exp_recip_proxy_us=special,max_proxy_us=compare,conversion_proxy_us=convert,
                all_sm_proxy_us=full,one_row_cta_proxy_us=row,mma_m16_clock_proxy_us=None,
                cold_ideal_us=io,dominant='HBM' if full==io else 'inspect scalar assumptions',
                critical_m=None,split_source_extra_bytes=6*elems)

def main():
    defs={}
    for r in data(E/'workloads.csv'):
        sid=r['scenario']
        t=sid[:2]
        if t not in ('T1','T2'):continue
        d={k:int(v) for k,v in (x.split('=') for x in r['axes'].split())}
        z=ideal(t,d)
        defs[sid]=dict(task=t,scenario=sid,axes=r['axes'],layer=r['layer'],
                      source=r['model'] if t=='T2' else r['input'],**z)
    assert len(defs)==18
    traced={(r['scenario'],r['program']):r for r in data(A/'traces.csv')}
    priors={(r['scenario'],r['program']):r for r in data(OLD/'bounds.csv') if r['task'] in ('T1','T2')}
    raw=[r for r in data(A/'invocations.csv') if r['scenario'] in defs and r['in_main']=='1']
    anchors={r['scenario']:r for r in raw if r['program']=='baseline'}
    assert len(anchors)==18 and len(raw)==63
    all_rows=[]
    groups=defaultdict(list)
    for r in raw:
        t,sid,n=r['task'],r['scenario'],r['program']
        b=anchors[sid]
        z=defs[sid]
        assert r['case_id']==b['case_id']==traced[sid,n]['case_id']
        assert int(r['caller'])==z['logical_bytes']
        assert int(r['pre_mhz'])*1e6 == int(r['post_mhz'])*1e6 == CYCLES
        if t=='T2':
            # Confirm observed row-per-block scheduling for all original cold traces.
            i={'baseline':0,'R2-S3':2,'R3-S4':3}[n]
            f=json.loads((A/f'profile-swiglu-{i}.json').read_text())
            calls=[c for c in f['calls'] if c['index']==int(sid[-2:])]
            assert len(calls)==100
            m=int(z['axes'].split()[0].split('=')[1])
            assert all(g['grid']==[m,1,1] for c in calls for g in c['gpu'])
            assert int(r['workspace'])==(z['split_source_extra_bytes']//3 if n=='baseline' else 0)
        tc,tw,bc,bw=[float(x) for x in (r['cold_us'],r['secondary_us'],b['cold_us'],b['secondary_us'])]
        floor=z['cold_ideal_us']
        stress=z['one_row_cta_proxy_us'] if t=='T2' else z['mma_m16_clock_proxy_us']
        assert stress>=floor and stress<=min(tc,bc)
        result=sol(tc,bc,floor)
        if n!='baseline':
            old=priors[sid,n]
            assert math.isclose(floor,float(old['optimistic_us']),abs_tol=1e-12)
            assert math.isclose(result,float(old['illustrative_v1_eq2']),abs_tol=1e-12)
        row=dict(task=t,scenario=sid,program=n,cold_us=tc,warm_us=tw,
                 cold_speedup=bc/tc,warm_speedup=bw/tw,cold_div_warm=tc/tw,
                 ideal_us=floor,cold_ideal_div_measured=floor/tc,
                 logical_gb_s=z['logical_bytes']/tc/1000,
                 dense_tops=z['dense_ops']/tc/1e6 if z['dense_ops'] else None,
                 exploratory_eq3_cold=result,conditional_proxy_us=stress,
                 proxy_div_measured=stress/tc,conditional_eq3=sol(tc,bc,stress),
                 peak_extra_torch_bytes=int(r['workspace']),case_id=r['case_id'])
        all_rows.append(row);groups[t,n].append(row)
    summary=[]
    for (t,n),rs in groups.items():
        assert len(rs)==9
        def g(key):return gm(x[key] for x in rs)
        def avg(key):return mean(x[key] for x in rs)
        line=dict(task=t,program=n,count=len(rs),cold_geo_us=g('cold_us'),warm_geo_us=g('warm_us'),
                  cold_speedup=g('cold_speedup'),warm_speedup=g('warm_speedup'),
                  cold_div_warm=g('cold_div_warm'),
                  warm_faster=sum(x['cold_us']>x['warm_us'] for x in rs),
                  ideal_ratio_geo=g('cold_ideal_div_measured'),
                  conditional_ratio_geo=g('proxy_div_measured'),
                  mean_exploratory_score=avg('exploratory_eq3_cold'),
                  mean_conditional_score=avg('conditional_eq3'))
        summary.append(line)
        print(t,n,*(round(x,5) for x in list(line.values())[3:]))
    write('model.csv',list(defs.values()))
    write('hardware-by-case.csv',all_rows)
    write('hardware-summary.csv',summary)
    for s in defs.values():
        print(s['scenario'],s['dominant'],*(round(s[k] or 0,4) for k in ['cold_ideal_us','all_sm_proxy_us','one_row_cta_proxy_us','mma_m16_clock_proxy_us','critical_m']))

if __name__=='__main__':
    main()
