import tempfile
import unittest
from pathlib import Path
from futureonaut_xai import export_learning_lab

class TestLearning(unittest.TestCase):
    def test_self_contained_export(self):
        with tempfile.TemporaryDirectory() as d:
            out=export_learning_lab(Path(d)/'lab.html',defaults={'depth':3,'dataset':'and'})
            html=out.read_text()
            self.assertIn('worker-source',html)
            self.assertIn('"default": 3',html)
            self.assertNotIn('__MANIFEST__',html)
            self.assertNotIn('__WORKER__',html)
    def test_invalid_default(self):
        with self.assertRaises(ValueError):
            export_learning_lab(defaults={'depth':99})
