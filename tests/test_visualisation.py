import json
import tempfile
import unittest
from pathlib import Path
from futureonaut_xai import Trace, export_html
from futureonaut_xai.neural import MLP

class TestVisualisation(unittest.TestCase):
    def test_self_contained(self):
        with tempfile.TemporaryDirectory() as d:
            trace=MLP([2,3,1]).trace_forward([1,0])
            path=trace.visualize(Path(d)/'viz.html')
            html=path.read_text()
            self.assertIn('browser_recomputed',html)
            self.assertIn('mlp_prediction',html)
            self.assertNotIn('__DATA__',html)
            self.assertNotIn('<script src=',html)
    def test_escape(self):
        t=Trace('demo');t.emit('x',state={'input':'</script><script>alert(1)</script>'})
        with tempfile.TemporaryDirectory() as d:
            h=export_html({'<test>':t},Path(d)/'x.html').read_text()
            self.assertNotIn('</script><script>alert(1)',h)
            raw=h.split('id="fx-data" type="application/json">')[1].split('</script>')[0]
            self.assertEqual(json.loads(raw)['<test>']['events'][0]['state']['input'],'</script><script>alert(1)</script>')
    def test_reject_empty(self):
        with self.assertRaises(ValueError):export_html(Trace('empty'))
