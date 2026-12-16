import unittest
import numpy as np
from futureonaut_xai.neural import MLP
from futureonaut_xai.optim import clip_gradients

class ObservableTests(unittest.TestCase):
    def test_global_clip(self):
        g={'w':np.array([3.,4.]),'b':np.array([12.])}
        out,t=clip_gradients(g,5.)
        np.testing.assert_allclose(out['w'],g['w']*5/13)
        self.assertAlmostEqual(t.events[0]['metrics']['norm_after'],5.)
        np.testing.assert_array_equal(g['w'],[3,4])
    def test_value_clip(self):
        out,t=clip_gradients({'w':[-3.,0,4.]},2.,mode='value')
        np.testing.assert_array_equal(out['w'],[-2,0,2])
        self.assertIsNone(t.events[0]['state']['scale'])
    def test_zero_and_small(self):
        for g in ([0.,0.],[.1,.2]):
            out,t=clip_gradients({'w':g},1.)
            np.testing.assert_array_equal(out['w'],g)
            self.assertEqual(t.events[0]['state']['scale'],1)
    def test_invalid_clip(self):
        for g,threshold in [({'w':[np.nan]},1),({'w':[1]},0),({},1)]:
            with self.assertRaises(ValueError): clip_gradients(g,threshold)
    def test_forward_replay(self):
        m=MLP([2,3,2],output_activation='linear')
        t=m.trace_forward([.3,-.4]); current=np.array([.3,-.4])
        for e in t.events[1:-1]:
            s=e['state']; w=np.array(s['weights'])
            np.testing.assert_allclose(w*current,np.array(s['contributions']))
            np.testing.assert_allclose(w@current+s['biases'],s['weighted_sum'])
            current=np.array(s['outputs'])
        np.testing.assert_allclose(current,m.predict([.3,-.4])[0])
    def test_gradients_finite_difference(self):
        x=np.array([[.2,.7],[-.4,.1]]); y=np.array([[.2,.1],[.5,.9]])
        for act in ('tanh','sigmoid','relu','linear'):
            m=MLP([2,3,2],activation=act,output_activation='sigmoid'); _,g,_=m.gradients(x,y)
            for i,(w,b) in enumerate(zip(m.weights,m.biases)):
                for name,p in [(f'W{i+1}',w),(f'b{i+1}',b)]:
                    for idx in np.ndindex(p.shape):
                        orig=p[idx]; p[idx]=orig+1e-6; plus=np.mean((m.predict(x)-y)**2)
                        p[idx]=orig-1e-6; minus=np.mean((m.predict(x)-y)**2); p[idx]=orig
                        self.assertAlmostEqual(g[name][idx],(plus-minus)/2e-6,places=7)
    def test_clipped_update_replay(self):
        m=MLP([2,3,1]); t=m.train_step([[2.,3.]],[1.],learning_rate=.2,max_norm=.01)
        s=next(e['state'] for e in t.events if e['kind']=='parameter_update')
        for k in s['before']:
            np.testing.assert_allclose(np.array(s['before'][k])-.2*np.array(s['applied_gradients'][k]),s['after'][k])
        e=next(e for e in t.events if e['kind']=='gradient_clipping')
        self.assertLessEqual(e['metrics']['norm_after'],.01+1e-12)
    def test_xor_learns(self):
        x=[[0,0],[0,1],[1,0],[1,1]]; y=[0,1,1,0]
        m=MLP([2,4,1],seed=42); t=m.fit(x,y,epochs=1200,learning_rate=.7,max_norm=1.,trace_every=100)
        np.testing.assert_array_equal((m.predict(x).ravel()>=.5).astype(int),y)
        self.assertLess(t.events[-1]['metrics']['loss_after'],.02)
        self.assertEqual(len(t.events),1200)
        self.assertIn('detail',t.events[-1]['state'])
    def test_trace_snapshot(self):
        m=MLP([2,2,1]); t=m.trace_forward([1,0]); before=t.to_dict()
        m.train_step([[1,0]],[1]); self.assertEqual(before,t.to_dict())
    def test_shapes(self):
        m=MLP([2,2,1])
        with self.assertRaises(ValueError):m.predict([1])
        with self.assertRaises(ValueError):m.trace_forward([[1,0],[0,1]])
        with self.assertRaises(ValueError):m.gradients([[1,0]],[[1,2]])
