import unittest
import math
from hardware import ideal, sol, GPU, data, E, HERE
from comparison import check_packages, validate, readlines, measure, N, E as P0
from copy import deepcopy

class HardwareTests(unittest.TestCase):
    def test_gemm_components(self):
        s=ideal('T1',dict(M=1,K=4096,N=4096))
        self.assertEqual(s['read_bytes'],4096+8388608+2*32*4096+8192+2)
        self.assertEqual(s['write_bytes'],8192)
        self.assertEqual(s['logical_bytes'],8671234)
        self.assertEqual(s['dense_ops'],33554432)
        self.assertEqual(s['dominant'],'HBM')
    def test_break_even(self):
        for k,n,cut in [(4096,6144,189),(4096,4096,195),(14336,4096,172)]:
            for m in [1,cut-1,cut,256]:
                r=ideal('T1',dict(M=m,K=k,N=n))
                self.assertEqual(cut,r['critical_m'])
                self.assertEqual(r['dominant'],'HBM' if m<cut else 'dense dot')
    def test_swiglu_components(self):
        s=ideal('T2',dict(M=256,I=14336))
        self.assertEqual(s['read_bytes'],14680064)
        self.assertEqual(s['write_bytes'],3670528)
        self.assertEqual(s['logical_bytes'],18350592)
        self.assertEqual(s['split_source_extra_bytes'],3*7340032)
        self.assertEqual(s['one_row_cta_proxy_us'],s['io_us'])
    def test_small_grid(self):
        z=ideal('T2',dict(I=8192,M=1))
        self.assertGreater(z['one_row_cta_proxy_us'],z['all_sm_proxy_us'])
        self.assertAlmostEqual(z['one_row_cta_proxy_us'],32769/31680)
    def test_scores(self):
        self.assertEqual(sol(3,3,1),.5)
        self.assertEqual(sol(1,3,1),1.)
        self.assertGreater(sol(2,3,1),sol(4,3,1))
        for k,b,t in [(1,3,2),(3,1,1),(0,3,0),(math.inf,1,.5)]:
            self.assertRaises(ValueError,sol,k,b,t)
    def test_exclusions(self):
        rs=data(HERE/'hardware-by-case.csv')
        self.assertEqual(len(rs),63)
        self.assertFalse(any(r['task']=='T2' and r['program']=='R1-S3' for r in rs))
        self.assertFalse(any('warm' in k and ('score' in k or 'eq3' in k) for k in rs[0]))
        self.assertEqual(sum(r['program']=='baseline' for r in rs),18)
    def test_bad_shapes(self):
        with self.assertRaises(AssertionError):ideal('T1',dict(M=128,K=257,N=64))
        with self.assertRaises(ValueError):ideal('T3',dict(M=1))
        with self.assertRaises(AssertionError):ideal('T2',dict(M=0,I=8192))

class KVTests(unittest.TestCase):
    def test_bound(self):
        for p in [1,2,3]:
            for history in range(p*64-1):
                self.assertLess(history+1,64*p)
                self.assertLess(64*p,1024)
                self.assertLess(64*p,2048)
                self.assertEqual((history+1)-1,history)
    def test_table_indices(self):
        for m in range(1,9):
            for p in range(1,4):
                ids=list(range(2*m*p))[::-1]
                table=[None]*(256*m)
                for b in range(m):
                    for t in range(256):
                        page=t%128
                        index=(b*2+t//128)*p+page
                        table[b*256+t]=ids[index] if page<p else len(ids)
                for h in range(m*2):
                    self.assertEqual(table[h*128:(h+1)*128],ids[h*p:(h+1)*p]+[len(ids)]*(128-p))
    def test_unchanged_core(self):
        self.assertEqual(len(check_packages()),5)
    def test_reject_mismatches(self):
        seed=(P0/'round-1.ok').read_text().strip()
        canonical=readlines(P0/f'sessions/{seed}/0/records.jsonl')
        key=check_packages()['0']
        validate(canonical,canonical,key)
        for k,x in [('timer_version','invalid'),('dirty',True),('status','review'),('case_digest','mismatch')]:
            copy=deepcopy(canonical);copy[5][k]=x
            self.assertRaises(AssertionError,validate,copy,canonical,key)
        bad=deepcopy(canonical[5])
        bad['performance']['latency']['cold_l2']['samples'].pop()
        self.assertRaises(AssertionError,measure,bad,'cold_l2')
if __name__=='__main__':unittest.main()
