import json
import unittest

import numpy as np
import pandas as pd

from data import engineer, simulate
from engine import X, build, choose, drift, explain, fit, metrics, scores, top


class OperationalRisk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,cls.test,cls.report=build()
        cls.frame=engineer(cls.raw)

    def test_seed(self):
        pd.testing.assert_frame_equal(self.raw,simulate())

    def test_sample_sizes(self):
        self.assertEqual(self.report['samples'],dict(training=2400,validation=600,holdout=1200))
        self.assertEqual(len(self.raw),4800)
        self.assertEqual(self.test.groupby('forecast').size().tolist(),[100]*12)

    def test_no_future_data(self):
        changed=self.raw.copy()
        changed.loc[changed.month>='2025-01','failed']=0
        changed.loc[changed.month>='2025-01','overdue']=999
        def before(df):
            return df.loc[df.forecast<='2025-01',X]
        pd.testing.assert_frame_equal(before(self.frame),before(engineer(changed)))

    def test_alignment(self):
        row=self.frame.iloc[0]
        source=self.raw[self.raw.control==row.control].sort_values('month')
        self.assertEqual(row.forecast,'2022-07')
        self.assertEqual(row.target,source.iloc[6].failed)
        self.assertEqual(row.prior_failures,source.iloc[:6].failed.sum())
        self.assertEqual(row.incident_sum,source.iloc[3:6].incidents.sum())

    def test_snapshot_without_labels(self):
        future=self.frame[self.frame.target.isna()]
        self.assertEqual(len(future),100)
        self.assertEqual(set(future.forecast),{'2026-01'})
        with self.assertRaises(ValueError):
            fit(self.frame)
        with self.assertRaises(ValueError):
            metrics(future,'rule')

    def test_input_quality(self):
        for raw in [self.raw.drop(index=100),pd.concat([self.raw,self.raw.iloc[:1]]),
                    self.raw.assign(coverage=101),self.raw.assign(changes=-1)]:
            with self.assertRaises(ValueError):
                engineer(raw)

    def test_equal_capacity(self):
        for name in self.report['holdout']:
            picks=top(self.test,name,20)
            self.assertTrue(picks.groupby('forecast').size().eq(20).all())
            self.assertEqual(len(picks),240)

    def test_tie_break_order(self):
        tied=self.test.assign(rule=1).sample(frac=1,random_state=42)
        self.assertEqual(set(top(tied,'rule',1).control),{'C001'})

    def test_invalid_capacity(self):
        for n in [0,101,-1,True,.5]:
            with self.assertRaises(ValueError):
                top(self.test,'rule',n)

    def test_confusion_counts(self):
        for m in self.report['holdout'].values():
            self.assertEqual(m['hits']+m['false_alarms'],240)
            self.assertEqual(m['hits']+m['missed'],int(self.test.target.sum()))

    def test_selection_tie_prefers_linear(self):
        self.assertEqual(choose(self.test.assign(logistic=1,xgboost=1)),'logistic')

    def test_no_positive_cases(self):
        m=metrics(self.test.assign(target=0),'rule')
        self.assertIsNone(m['recall'])
        self.assertIsNone(m['auc'])
        self.assertIsNone(m['brier'])

    def test_explanations_reconstruct_scores(self):
        past=self.frame[self.frame.forecast<'2025-01']
        models=fit(past)
        sample=self.test.iloc[:25]
        for name,model in models.items():
            effects,bias=explain(sample,models,name)
            reconstructed=1/(1+np.exp(-effects.sum(axis=1)-bias))
            np.testing.assert_allclose(reconstructed,model.predict_proba(sample[X])[:,1],atol=1e-5)

    def test_queue(self):
        queue=self.report['queue']
        self.assertEqual(len(set(q['control'] for q in queue)),100)
        probs=[q['probability'] for q in queue]
        self.assertTrue(all(0<=p<=1 for p in probs))
        self.assertEqual(probs,sorted(probs,reverse=True))

    def test_no_shift(self):
        self.assertFalse(any(r['flag'] for r in drift(self.test,self.test)))

    def test_calibration_population(self):
        self.assertEqual(sum(c['count'] for c in self.report['calibration']),1200)

    def test_portable_json(self):
        self.assertEqual(json.loads(json.dumps(self.report,allow_nan=False))['chosen'],self.report['chosen'])
