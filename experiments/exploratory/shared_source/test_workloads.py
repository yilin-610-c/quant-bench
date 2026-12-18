"""CPU integration and routing tests. File-integrity tests do not represent candidate errors."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import workloads as w
from adapters import r4_source,ADAPTERS,task2,FUNCTION,torch,FIELDS
from regressions import c2_pair,t2_pair


class Workloads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta,cls.src=r4_source()

    def test_cross_split_and_duplicate_sources(self):
        with self.assertRaisesRegex(ValueError,"crosses splits"):
            w.validate_meta([self.meta,dict(self.meta,source_id="new",split="holdout")])
        with self.assertRaisesRegex(ValueError,"repeated source"):
            w.validate_meta([self.meta,self.meta])

    def test_incomplete_and_wrong_role(self):
        with self.assertRaisesRegex(ValueError,"incomplete"):
            w.validate_arrays(self.meta,{'x':self.src['x'],'gate':self.src['gate']})
        with self.assertRaisesRegex(ValueError,"role"):
            w.validate_meta([dict(self.meta,role="attention_query")])
        with self.assertRaisesRegex(ValueError,"mismatch"):
            w.validate_arrays(self.meta,{"x":self.src["x"][1:]})

    def test_width_alone_does_not_authorize_projection(self):
        meta=dict(self.meta)
        del meta["projection"]
        rec,_,_=w.derive(meta,self.src,"t1_down")
        self.assertEqual(rec["status"],"incompatible")
        rec,_,_=w.derive(meta,{"x":self.src["x"]},"t2")
        self.assertEqual(rec["status"],"incompatible")

    def test_excluded_input_is_not_a_failed_program(self):
        bad={k:np.zeros_like(v[:1]) for k,v in self.src.items()}
        rec,x,y=w.derive(self.meta,bad,"t2")
        self.assertEqual((rec["status"],x,y),("outside_domain",None,None))
        data,answer,_=ADAPTERS["fp8"](self.meta,bad)
        self.assertTrue((answer["scales"]==2.0**-22).all())
        self.assertEqual(data["X"].shape,bad["x"].shape)

    def test_same_dataset_after_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/"example"
            w.build(out,[(self.meta,self.src)],list(ADAPTERS))
            rows=w.replay(out)
            self.assertEqual(len(rows),4)
            self.assertTrue(all(r["status"]=="ready" for r in rows))
            loaded={r["task"]:w.load_inputs(out,r) for r in w.read_jsonl(out/"workloads.jsonl")}
            # No target output or evaluator private record in the outward ABI.
            self.assertEqual(set(loaded["t2"]),{"X"})
            self.assertEqual(set(loaded["t1_down"]),{"A","ascales",*FIELDS})
            self.assertEqual(set(loaded["fp8"]),{"X"})
            _,exp,_=task2(self.meta,self.src)
            self.assertTrue(np.array_equal(exp["codes"],loaded["t1_down"]["A"]))
            self.assertTrue(np.array_equal(exp["scales"],loaded["t1_down"]["ascales"]))
            with self.assertRaises(FileExistsError):
                w.build(out,[(self.meta,self.src)],["t2"])

    def test_recover_real_agent_cases(self):
        fail,ok=list(c2_pair())
        self.assertEqual((fail["historical_bad_outputs"],ok["historical_bad_outputs"]),(7864,0))
        self.assertEqual((fail["cpu_diagnostic"]["changed_codes"],ok["cpu_diagnostic"]["changed_codes"]),(3,0))
        a,b=list(t2_pair())
        self.assertTrue(a["historical_pass"] and b["historical_pass"])
        self.assertEqual((a["exact_would_pass"],b["exact_would_pass"]),(False,True))

    def test_input_paths_are_local(self):
        with self.assertRaises(ValueError):
            w.safe_file(Path("."),"../secret.npz")

if __name__=="__main__":
    unittest.main()
