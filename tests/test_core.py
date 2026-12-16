import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from futureonaut_xai import math, transformers, evaluation, world_models

class TestStarter(unittest.TestCase):
    def test_gradient(self):
        x,t=math.gradient_descent(lambda x: np.sum(x*x),lambda x:2*x,[4.],steps=30)
        self.assertLess(abs(x[0]),.01)
        self.assertEqual(len(t.events),31)
    def test_attention(self):
        output,t=transformers.attention(np.eye(3),np.eye(3),np.eye(3),causal=True)
        w=np.array(t.events[1]['state']['weights'])
        np.testing.assert_allclose(w.sum(1),1)
        np.testing.assert_allclose(np.triu(w,1),0)
        np.testing.assert_allclose(output,w)
    def test_evaluation(self):
        t=evaluation.overfitting(seed=42)
        self.assertEqual(t.to_dict(),evaluation.overfitting(seed=42).to_dict())
        self.assertLessEqual(t.events[-1]['metrics']['train_mse'],t.events[0]['metrics']['train_mse'])
        with tempfile.TemporaryDirectory() as d:
            p=t.export(Path(d)/'trace.json')
            self.assertEqual(json.loads(p.read_text())['schema_version'],'1.0')
    def test_world_model(self):
        rng=np.random.default_rng(42)
        s=rng.normal(size=(100,1)); a=rng.normal(size=(100,1))
        model=world_models.LinearWorldModel(); model.fit(s,a,s+a)
        np.testing.assert_allclose(model.predict([2],[1]),[3],atol=1e-10)
        action,t=model.plan([0],[[-1],[1]],horizon=3,reward=lambda s,a:s[0])
        np.testing.assert_allclose(action,[1]); self.assertEqual(len(t.events),9)
    def test_candidate_limit(self):
        m=world_models.LinearWorldModel(); m.fit([[0],[1]],[[1],[1]],[[1],[2]])
        with self.assertRaises(ValueError):
            m.plan([0],[[-1],[1]],horizon=20,reward=lambda s,a:0)

if __name__=='__main__': unittest.main()
