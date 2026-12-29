import csv
import json
import shutil
import uuid
import unittest
from pathlib import Path
from unittest.mock import patch
import check_project
from qrshadow.files import ROOT


class ReviewChecks(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'results/review'
        parent.mkdir(exist_ok=True)
        self.root = parent/('test-'+uuid.uuid4().hex)
        self.root.mkdir()
        self.addCleanup(self.clean_temp)
        for name in ('data/manifest.json','results/test/per_image.csv','results/test/summary.json'):
            target = self.root/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,target)

    def clean_temp(self):
        if self.root.resolve().parent != (ROOT/'results/review').resolve():
            raise ValueError('unexpected cleanup path')
        shutil.rmtree(self.root)

    def test_wrong_outcome_rejected(self):
        target = self.root/'results/test/per_image.csv'
        with target.open(encoding='utf-8-sig',newline='') as f:
            rows = list(csv.DictReader(f))
        rows[0]['success'] = str(1-int(rows[0]['success']))
        with target.open('w',encoding='utf-8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        with patch.object(check_project,'ROOT',self.root):
            with self.assertRaisesRegex(ValueError,'success label'):
                check_project.statistics()

    def test_wrong_interval_rejected(self):
        target = self.root/'results/test/summary.json'
        data = json.loads(target.read_text(encoding='utf-8'))
        data['summary'][0]['ci_low'] += .01
        target.write_text(json.dumps(data),encoding='utf-8')
        with patch.object(check_project,'ROOT',self.root):
            with self.assertRaisesRegex(ValueError,'interval'):
                check_project.statistics()


if __name__=='__main__':
    unittest.main()
