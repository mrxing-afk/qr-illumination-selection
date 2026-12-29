import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from qrshadow.files import ROOT, load_json
from qrshadow.experiment import read_rows
from qrshadow.methods import METHODS


def run():
    manifest = load_json(ROOT/'data/manifest.json')
    frozen = load_json(ROOT/'configs/frozen.json')
    assert hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest() == frozen['manifest_sha256']
    records = [r for r in manifest if r['split']=='test']
    truth = {r['image']:r for r in records}
    rows = read_rows(ROOT/'results/test/per_image.csv')
    expected = {(p,m) for p in truth for m in METHODS}
    assert len(rows)==len(expected)==8640
    assert {(r['image'],r['method']) for r in rows} == expected
    for r in rows:
        assert int(r['success']) == (r['decoded']==truth[r['image']]['payload'])
        assert int(r['wrong']) == (bool(r['decoded']) and r['decoded']!=truth[r['image']]['payload'])
        assert r['qr_id']==truth[r['image']]['qr_id']
    s=load_json(ROOT/'results/test/summary.json')
    counts={m:sum(int(r['success']) for r in rows if r['method']==m) for m in METHODS}
    for stat in s['summary']:
        assert np.isclose(stat['success_rate'],counts[stat['method']]/960)
    provenance=load_json(ROOT/'results/test/completed.json')
    changes=[]
    for name,checksum in provenance['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=checksum:changes.append(name)
    assert not changes, changes
    archive=ROOT/'results/test/source_at_test.zip'
    if not archive.exists():
        with ZipFile(archive,'w',ZIP_DEFLATED) as z:
            for p in sorted((ROOT/'qrshadow').glob('*.py')):
                z.write(p,str(p.relative_to(ROOT)))
            for name in ('run_experiment.py','configs/frozen.json','requirements-lock.txt'):
                z.write(ROOT/name,name)
    report={'rows':len(rows),'images':len(records),'methods':len(METHODS),'correct_counts':counts,
            'ground_truth_consistency':True,'summary_consistency':True,'source_matches_test':True,
            'source_archive':str(archive.relative_to(ROOT))}
    (ROOT/'results/test/verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    run()
