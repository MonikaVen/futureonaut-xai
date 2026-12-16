import unittest
import numpy as np
from futureonaut_xai.sequence import tcn, temporal_convolution

class TCNTests(unittest.TestCase):
    def test_taps(self):
        np.testing.assert_allclose(temporal_convolution([1,2,3,4],dilation=2),[.5,1,2,3])
    def test_field_and_impulse(self):
        x=[1]+[0]*23
        for dilation in (False,True):
            for m in (1,2):
                y,t=tcn(x,dilated=dilation,convolutions_per_block=m)
                r=1+m*(7 if dilation else 3)
                self.assertEqual(t.events[-1]['metrics']['receptive_field'],r)
                self.assertTrue(np.all(y[:r]>0));self.assertTrue(np.all(y[r:]==0))
    def test_future_and_residual(self):
        a=np.arange(24.)/24;b=a.copy();b[13]+=2
        for act in ('linear','tanh','relu'):
            y,t=tcn(a,activation=act,residual=True);z,_=tcn(b,activation=act,residual=True)
            np.testing.assert_array_equal(y[:13],z[:13])
            c,r=t.events[:2];np.testing.assert_allclose(r['state']['output'],np.array(c['state']['output'])+r['state']['skip'])
    def test_invalid(self):
        with self.assertRaises(ValueError):temporal_convolution([1],dilation=0)
        with self.assertRaises(ValueError):tcn([1],blocks=0)
