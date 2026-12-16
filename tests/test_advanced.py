import importlib.util,json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from futureonaut_xai import run_lab,advanced_catalogue,export_advanced_academy
from futureonaut_xai.advanced.math_search import Value
from futureonaut_xai.advanced import LABS

def events(t,k):return [e for e in t.events if e['kind']==k]
class AdvancedTests(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(set(LABS),{x['id'] for x in advanced_catalogue()['labs']})
    def test_autodiff_shared_graph(self):
        x=Value(.7);y=x*x+x;z=y*y;z.backward();self.assertAlmostEqual(x.grad,2*(.7**2+.7)*(2*.7+1));z.backward();self.assertAlmostEqual(x.grad,2*(.7**2+.7)*(2*.7+1))
    def test_bayes_and_kl(self):
        t=run_lab('probability');self.assertAlmostEqual(t.events[0]['metrics']['posterior'],.09/.135);m=events(t,'information')[0]['metrics'];self.assertGreaterEqual(m['kl'],0);self.assertAlmostEqual(m['cross_entropy'],m['entropy']+m['kl'])
    def test_optimizer_updates(self):
        t=run_lab('optimizers',steps=20);self.assertEqual(len(t.events),80)
        for e in t.events:
            s=e['state'];w=np.array(s['old']);expected=w-s['learning_rate']*np.array(s['update'])-(s['learning_rate']*.01*w if s['optimizer']=='adamw' else 0);np.testing.assert_allclose(s['new'],expected,atol=1e-14)
    def test_search(self):
        t=run_lab('reasoning');m=events(t,'minimax')[0]['metrics'];self.assertEqual(m['value'],m['full_value']);self.assertLessEqual(m['pruned_leaves'],m['full_leaves']);self.assertAlmostEqual(t.events[-1]['metrics']['normalization'],1)
    def test_em(self):
        t=run_lab('mixture');e=events(t,'em');v=[a['metrics']['log_likelihood_before_update'] for a in e];self.assertTrue(all(b>=a-1e-9 for a,b in zip(v,v[1:])));np.testing.assert_allclose(np.sum(e[-1]['state']['responsibilities'],axis=1),1)
    def test_config_validation(self):
        with self.assertRaises(ValueError):run_lab('probability',prior=2)
        with self.assertRaises(ValueError):run_lab('probability',nonsense=42)
    def test_html(self):
        with TemporaryDirectory() as d:
            h=export_advanced_academy(Path(d)/'a.html').read_text();self.assertNotIn('__ADVANCED_DATA__',h);self.assertIn('Recorded Python',h);self.assertIn('latent_world',h)

@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('sklearn'),'optional advanced extras not installed')
class AdvancedIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs={k:run_lab(k) for k in LABS}
    def test_all_labs_finite(self):
        for k,t in self.runs.items():
            with self.subTest(lab=k): self.assertTrue(t.events);json.dumps(t.to_dict(),allow_nan=False);self.assertTrue(all(e['step']==i for i,e in enumerate(t.events)))
    def test_classifiers(self):
        self.assertEqual(len(events(self.runs['classifiers'],'classifier')),5)
    def test_gate_reconstruction(self):
        for e in events(self.runs['sequence'],'gates'):self.assertLess(e['metrics']['reconstruction_error'],1e-6)
        self.assertEqual(len(events(self.runs['sequence'],'forecast')),6)
    def test_transformer_mask_cache(self):
        e=events(self.runs['language'],'transformer')[0];a=np.array(e['state']['attention']);self.assertLess(e['metrics']['cache_error'],1e-5);np.testing.assert_allclose(a.sum(-1),1,atol=1e-6);self.assertEqual(np.triu(a,k=1).max(),0)
    def test_attribution(self):
        t=self.runs['explainability'];self.assertLess(events(t,'exact_baseline_shapley')[0]['metrics']['completeness_error'],1e-10);self.assertLess(events(t,'integrated_gradients')[0]['metrics']['completeness_error'],.02);self.assertEqual(np.array(events(t,'grad_cam')[0]['state']['heatmap']).shape,(8,8))
    def test_rl_ppo_clipping(self):
        for e in events(self.runs['rl'],'ppo_update'):
            r=np.array(e['state']['ratios']);np.testing.assert_allclose(e['state']['clipped_ratios'],np.clip(r,.8,1.2),atol=1e-7)
        self.assertEqual(len(events(self.runs['rl'],'policy_eval')),3)
    def test_world_planning(self):
        e=events(self.runs['latent_world'],'latent_plan')[0];self.assertEqual(len(e['state']['candidates']),27);self.assertEqual(e['state']['selected']['cost'],min(x['cost'] for x in e['state']['candidates']))
        for e in events(self.runs['uncertainty_planning'],'risk_sensitive_plan'):
            s=e['state'];objective=lambda x:x['mean_cost']+s['risk_weight']*x['cost_std'];self.assertAlmostEqual(objective(s['selected']),min(map(objective,s['candidates'])))
    def test_permissions(self):
        for e in events(self.runs['trustworthy'],'permission'):
            s=e['state'];self.assertEqual(s['allowed'],s['tool']=='read' or s['tool']=='write' and s['approved'])
    def test_bpe(self):
        s=events(self.runs['tokenization'],'heldout_tokenization')[0]['state'];self.assertEqual(''.join(s['tokens']),'robotics</w>')
    def test_calibration_split(self):
        e=events(self.runs['reliability'],'cross_validation')[0];self.assertEqual(sum(e['state']['split_sizes']),500);self.assertEqual(len(e['state']['fold_aucs']),5)
