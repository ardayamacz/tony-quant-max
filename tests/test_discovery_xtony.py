import unittest,math,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from discovery_xtony import RULES,NAMES,manifest,select_top,session_returns,stats,adaptive_rules,settle,eligible

class TestDiscovery(unittest.TestCase):
    def test_exhaustive_manifest(self):
        self.assertEqual(len(NAMES),78)
        self.assertEqual(len(RULES),83253)
        self.assertEqual(len(set(RULES)),len(RULES))
        for k in (1,2,3):self.assertEqual(sum(len(r)==k for r in RULES),math.comb(78,k))
        self.assertEqual(sum(len(r)>=4 for r in RULES),4096)
    def test_bitset_matches_brute_force(self):
        rng=np.random.default_rng(7);m=rng.random((19,7))>.5
        rows=[{"positive":hex(sum(1<<j for j,v in enumerate(r) if v))} for r in m]
        rules=manifest(tuple(range(7)),10)
        got=select_top(rows,rules,tuple(range(7)))
        for i,r in enumerate(rules):
            expected=np.flatnonzero(m[:,list(r)].all(axis=1))[:3].tolist()
            expected += [len(rows)]*(3-len(expected))
            self.assertEqual(got[i].tolist(),expected)
    def test_missing_is_not_cash(self):
        snap={"rows":[{"positive":"0x1"},{"positive":"0x2"}]}
        result={"returns":[None,.02],"market_return":-.01}
        v,active,base=session_returns(snap,result,[(0,),(1,),(2,)])
        self.assertTrue(np.isnan(v[0]));self.assertAlmostEqual(v[1],.002)
        self.assertEqual(v[2],0);self.assertFalse(active[2]);self.assertTrue(np.isnan(base))
        s=stats([(snap,result)],[(0,),(1,),(2,)])
        self.assertEqual(s["obs"].tolist(),[0,1,1])
        self.assertFalse(eligible(s).any())
    def test_adaptive_new_rules(self):
        x=adaptive_rules([0,1,2,3,4,5,6,7,8,9],1,64)
        self.assertEqual(x,adaptive_rules([0,1,2,3,4,5,6,7,8,9],1,64))
        self.assertTrue(x);self.assertTrue(all(4<=len(r)<=8 and r not in set(RULES) for r in x))
    def test_no_same_session_settlement(self):
        f=pd.DataFrame({"open":[10.,10.,10.],"high":[11.,11.,11.],"low":[9.,9.,9.],"close":[10.,10.,10.],"adj_close":[10.,10.,10.],"volume":[100.]*3},index=["2026-12-15","2026-12-16","2026-12-17"])
        core=SimpleNamespace(load=lambda db,s:f)
        snap={"session":"2026-12-15","published":"2026-12-16T19:00:00+03:00","rows":[{"symbol":"A","factor":1.}]}
        self.assertIsNone(settle(snap,core,None,f,"2026-12-16"))
        self.assertEqual(settle(snap,core,None,f,"2026-12-17")["day"],"2026-12-17")
if __name__=="__main__":unittest.main()
