import hashlib
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from icml27.account import shapley, attribution, OUT
from icml27.temporal import components,variants,record
from icml27.timing import choose
from icml27.pool import match,center,quality,scale_swaps
from icml27.switch import commands

class Temporal(unittest.TestCase):
    def test_switch(self):
        a=np.array([.5,.4,.1,.3])
        b=np.array([.7,.6,-.3,-.2])
        y=commands(a,b,"swap7")
        np.testing.assert_allclose(y[0,:6],np.tile(a,(6,1)))
        np.testing.assert_allclose(y[0,6:],np.tile(b,(4,1)))
        np.testing.assert_allclose(y[0,:,:2],y[1,:,:2])
        np.testing.assert_allclose(y[0,:,2:],-y[1,:,2:])
        np.testing.assert_allclose(commands(a,b,"force7")+commands(a,b,"point7"),
                                   y+commands(a,b,"hold"),atol=1e-6)

    def test_scale_at_fixed_center(self):
        y=torch.tensor([[[-1.,0],[1.,0]],[[0.,-3],[0.,3]]],dtype=torch.double)
        u=scale_swaps(y)
        torch.testing.assert_close(y[0]*3,u[0])
        torch.testing.assert_close(y[1]/3,u[1])
        goal=torch.tensor([1.,-2.])
        self.assertTrue(torch.equal(((y-goal)**2).sum(-1).argmin(1),((u-goal)**2).sum(-1).argmin(1)))

    def test_controls(self):
        rng=torch.Generator().manual_seed(3)
        true,pred=[torch.randn(21,2,8,dtype=torch.float64,generator=rng) for _ in range(2)]
        v,ok,flip=variants(true,pred)
        self.assertTrue(ok.all())
        for i in range(8):
            for k,component in enumerate(components(v[i])):
                torch.testing.assert_close(component,components(pred if i&(1<<k) else true)[k])
        for k in range(3):
            a,b=v[7-(1<<k)],v[8+k]
            torch.testing.assert_close((a-pred).flatten(1).norm(dim=1),(b-pred).flatten(1).norm(dim=1))
        torch.testing.assert_close(v[6][:,1]-v[6][:,0],pred[:,1]-pred[:,0])
        self.assertFalse(variants(pred,pred*0)[1].any())

    def test_nonidentification_and_closure(self):
        true=torch.tensor([[[-1.],[1.]]],dtype=torch.float64)
        pred=true+1
        terminal=true*2
        for slopes,loss in [([1,3],0),([3,1],4)]:
            def suffix(x):
                return terminal+torch.tensor(slopes).reshape(1,2,1)*(x-pred)
            v,valid,flip=variants(true,pred)
            q=record([1],1,2,suffix(v),true,valid,flip)
            self.assertEqual(q.e6.item(),loss)
            self.assertEqual(q.e7.item(),1)
            self.assertEqual(shapley(q).center.item(),1-loss)
            y,valid2,flip2=variants(true,suffix(true))
            # The worse continuation still has a defined chord, as does the perfect one.
            frames=pd.concat([record([1],1,1,v,true,valid,flip),q,record([1],2,2,y,true,valid2,flip2)])
            table,_,info=attribution(frames)
            self.assertEqual(info["complete"],1)
            self.assertEqual(table.net.item(),1)
            self.assertAlmostEqual(table.closure.item(),0.)

    def test_selection(self):
        self.assertEqual(choose([0,1e-6,-1]),0)
        self.assertEqual(choose([0,2,1]),2)
        z=torch.arange(36,dtype=torch.double).reshape(3,4,3)
        target=z[0]+2
        matched=match(z,target)
        torch.testing.assert_close(center(matched),center(target).expand(3,1,3))
        torch.testing.assert_close(matched-center(matched),z-center(z))
        stats=quality(matched,target,target[0],torch.arange(4,dtype=torch.double),2.)
        self.assertTrue((stats.regret==0).all())
        self.assertTrue((stats.pair_accuracy==1).all())

    def test_accounting(self):
        path=OUT/"stage_comparison.csv"
        if not path.exists():
            self.skipTest("optional generated records")
        a=pd.read_csv(path)
        self.assertEqual(len(a),17)
        np.testing.assert_allclose(a["aggregate"]+a.length+a.angle,a.net,atol=2e-6)
        self.assertLess(a.max_abs_closure.max(),1e-4)
        self.assertLess(a.loc[a.family.str.endswith("linear"),"aggregate"].abs().max(),1e-6)
        q=pd.read_csv(OUT/"timing/coverage.csv")
        self.assertEqual(len(q),70)
        self.assertEqual(q.groupby("env")["sum"].nunique().max(),1)

    def test_holdout(self):
        path=OUT/"test_goals/freeze.json"
        if not path.exists():
            self.skipTest("optional planning records")
        plan=json.loads(path.read_text())
        self.assertEqual(hashlib.sha256(Path("icml27/holdout.py").read_bytes()).hexdigest(),plan["script"])
        d=pd.read_csv(OUT/"planning_test.csv")
        self.assertEqual(set(plan["seeds"]),set(d.seed))
        self.assertTrue(set(d.seed).isdisjoint(range(110,114)))
        self.assertEqual(len(d),1040)
        self.assertTrue(d.groupby(["task","seed"]).size().eq(13).all())
        self.assertTrue(d.groupby(["task","seed"]).goal_status.nunique().eq(1).all())
        for f in path.parent.glob("*.json"):
            if f==path:
                continue
            q=json.loads(f.read_text())
            self.assertEqual(q["horizons"],[6-(0 if q["controller"]=="fixed" else i) for i in range(len(q["horizons"]))])
            self.assertLessEqual(len(q["horizons"]),6)

if __name__=="__main__":
    unittest.main()
