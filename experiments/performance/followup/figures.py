"""Render two editable SVGs and source tables from the checked aggregates."""
from hardware import data, HERE, write
from html import escape
import sys

ink='#102F48'
soft='#405B70'
grid='#DBE5ED'
blue='#235790'
teal='#007868'
rust='#AC4C22'
width,height=1240,640

def start(label):
    global out
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
         '<title>'+escape(label)+'</title>',
         f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>']

def txt(x,y,s,size=28,c=ink,weight=400,align='start'):
    out.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{align}" fill="{c}" font-family="DejaVu Sans, Arial, sans-serif" font-size="{size}" font-weight="{weight}">{escape(s)}</text>')

def rect(x,y,w,h,c):
    out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}"/>')

def line(x,a,z,b,c=grid,w=2):
    out.append(f'<line x1="{x:.2f}" y1="{a:.2f}" x2="{z:.2f}" y2="{b:.2f}" stroke-width="{w}" stroke="{c}"/>')

def save(name):
    (HERE/f'{name}.svg').write_text('\n'.join(out+['</svg>']))

def t2():
    rows=[r for r in data(HERE/'hardware-summary.csv') if r['task']=='T2']
    raw=[r for r in data(HERE/'hardware-by-case.csv') if r['task']=='T2' and r['program']!='baseline']
    assert len(raw)==18 and all(float(x['cold_speedup'])>float(x['warm_speedup'])>1 for x in raw)
    base,second,third=rows
    assert [x['program'] for x in rows]==['baseline','R2-S3','R3-S4']
    a=[]
    for kind,s in [('cold','Cold L2'),('warm','Warm')]:
        for row in (third,second):
            a.append(dict(condition=s,program=row['program'],workloads=9,upstream_us=base[kind+'_geo_us'],
                          candidate_us=row[kind+'_geo_us'],speedup=row[kind+'_speedup']))
    write('t2-figure.csv',a)
    start('T2 | R3–S4 and the two-step QServe baseline under two L2 conditions')
    txt(36,53,'T2    SwiGLU + INT8 quantization',37,ink,700)
    rect(36,87,24,24,blue)
    txt(74,109,'QServe · two kernels',26)
    rect(465,87,24,24,teal)
    txt(503,109,'Agent R3 · one kernel',26)
    txt(1158,108,'Speedup',26,soft,500,'end')
    line(36,140,1200,140)
    x0=245
    for tick in range(0,21,5):
        x=x0+tick*35
        line(x,162,x,478,grid,2)
        txt(x,520,str(tick),25,soft,400,'middle')
    for i,d in enumerate(a[::2]):
        y=175+i*170
        txt(36,y+64,d['condition'],32,ink,700)
        for j,(k,c) in enumerate([('upstream_us',blue),('candidate_us',teal)]):
            v=float(d[k])
            rect(x0,y+j*62,v*35,48,c)
            txt(x0+v*35-13,y+34+j*62,f'{v:.2f}',28,'#FFFFFF',700,'end')
        txt(1176,y+71,f"{float(d['speedup']):.2f}×",48,ink,700,'end')
    txt(603,560,'Call latency (μs)  ·  Lower is faster',25,soft,400,'middle')
    txt(36,616,'H100  ·  Geometric mean over 9 workloads  ·  Warm runs use no deliberate L2 eviction',24,soft)
    save('t2-cache')

def t3():
    rs=[r for r in data(HERE/'kv4-summary.csv') if r['mode']=='cold_l2' and r['program'].startswith('R')]
    assert len(rs)==3
    start('T3 | Same three submissions, different KV4 wrappers for the same upstream attention code')
    txt(36,52,'T3    Same submissions, different baselines',37,ink,700)
    txt(36,108,'QServe attention with the',25,soft)
    rect(401,87,22,22,blue)
    txt(437,108,'original adapter',25,blue,700)
    rect(739,87,22,22,rust)
    txt(775,108,'revised adapter',25,rust,700)
    line(36,140,1200,140)
    x0=205
    mx=max(float(r[k]) for r in rs for k in ['original_div_this','updated_div_this'])
    limit=int(mx)+1
    sx=936/limit
    for t in range(limit+1):
        x=x0+t*sx
        line(x,164,x,493,soft if t==1 else grid,3 if t==1 else 2)
        txt(x,532,f'{t}×',25,soft if t!=1 else ink,700 if t==1 else 400,'middle')
    for i,d in enumerate(rs):
        y=211+115*i
        txt(36,y+11,d['program'].split('-')[0],33,ink,700)
        left=float(d['updated_div_this']); right=float(d['original_div_this'])
        if not (0<left<right): raise ValueError('Recheck direction')
        l=x0+left*sx;r=x0+right*sx
        line(l,y,r,y,'#BCCCD7',6)
        for x,c in [(l,rust),(r,blue)]:
            out.append(f'<circle cx="{x:.1f}" cy="{y}" r="13" fill="{c}"/>')
        if left > 1.06:
            rect(l+18,y-22,125,42,'#FFFFFF')
            txt(l+25,y+10,f'{left:.2f}×',30,rust,700)
        else:
            txt(l-24,y+10,f'{left:.2f}×',30,rust,700,'end')
        txt(r+24,y+10,f'{right:.2f}×',30,blue,700)
    txt(614,576,'Baseline time / submission time  ·  1× means a tie',25,soft,400,'middle')
    txt(36,623,'H100  ·  Cold L2  ·  5 workloads  ·  Median of 3 rounds  ·  Benchmark interface',24,soft)
    save('t3-adapters')

if __name__=='__main__':
    t2()
    if 't2' not in sys.argv:t3()
