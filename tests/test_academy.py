import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from futureonaut_xai import curriculum_manifest, export_academy

class AcademyTests(unittest.TestCase):
    def test_manifest(self):
        data = curriculum_manifest()
        self.assertEqual([w['week'] for w in data['weeks']], list(range(1,16)))
        for week in data['weeks']:
            self.assertEqual(len(week['lecture']),3)
            self.assertEqual(len(week['exercise']),3)
            self.assertTrue(week['papers'])
            for param in week['parameters']:
                self.assertIn(param['default'],param['values'])
    def test_html_export(self):
        with TemporaryDirectory() as d:
            p = export_academy(Path(d)/'academy.html')
            html = p.read_text()
            self.assertNotIn('__ACADEMY_MANIFEST__',html)
            self.assertNotIn('__BUILDER_HTML__',html)
            self.assertIn('var Academy',html)
            self.assertIn('World models',html)
            self.assertIn('builder-data',html)
