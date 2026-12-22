import unittest
import pandas as pd
from icml27.match_audit import episode_table, summarize

def fixture():
    rows = []
    for e in (2, 7):
        for kind, draw, c in [('error',-1,1),('true',-1,0),('force_centroid',-1,.5),('random',0,0),('random',1,1)]:
            rows.append(dict(episode=e, kind=kind, draw=draw, match_score=0., match_credit=c, physical_gap=2., match_regret=2*(1-c)))
    return pd.DataFrame(rows).sample(frac=1, random_state=4)

class MatchAuditTest(unittest.TestCase):
    def test_paired_draw_averaging(self):
        t = episode_table(fixture(), 2)
        self.assertEqual(len(t), 2)
        self.assertTrue((t['match_credit']['random'] == .5).all())
        s = summarize(fixture(), draws=2, reps=100, seed=1).set_index(['metric','comparison'])
        for metric, comp, expected in [('match_credit','error-minus-true',1),('match_credit','error-minus-random',.5),('match_regret','error-minus-true',-2)]:
            r = s.loc[(metric,comp)]
            self.assertEqual((r['mean'],r['lo'],r['hi']), (expected,expected,expected))
    def test_invalid_grids(self):
        d = fixture()
        with self.assertRaises(ValueError): episode_table(d.iloc[:-1], 2)
        with self.assertRaises(ValueError): episode_table(pd.concat([d,d.iloc[:1]]), 2)
        d = d.copy(); d.iloc[0, d.columns.get_loc('match_regret')] = 99
        with self.assertRaises(ValueError): episode_table(d, 2)

if __name__ == '__main__': unittest.main()
