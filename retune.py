from dataclasses import asdict, replace
from datetime import datetime
import hashlib
from qrshadow.experiment import candidates, evaluate, score
from qrshadow.files import ROOT, read_image, load_json, save_json
from qrshadow.methods import Parameters


def run():
    if (ROOT/'results/test/per_image.csv').exists():
        raise RuntimeError('Existing test results found. Tune only in a separate project copy before testing.')
    records=[r for r in load_json(ROOT/'data/manifest.json') if r['split']=='dev']
    cache=[(r,read_image(ROOT/r['image']),read_image(ROOT/r['clean'])) for r in records]
    p=Parameters();report=[]
    for method in ('gamma','clahe','sauvola','proposed'):
        best=None
        for i,candidate in enumerate(candidates(method)):
            if method=='proposed':
                candidate=replace(p,tile_fraction=candidate.tile_fraction,noise_scale=candidate.noise_scale)
            rows=[evaluate(r,method,candidate,im,clean) for r,im,clean in cache]
            stats=score(rows);key=(-stats['success_rate'],stats['bpe'],i)
            if best is None or key<best[0]:best=(key,candidate)
            report.append({'method':method,'candidate':i,'parameters':asdict(candidate),**stats})
            save_json(ROOT/'results/development/retuning.json',report)
            print(f'{method} {i+1}/9: {stats["success_rate"]:.4f}',flush=True)
        chosen=best[1]
        if method=='gamma':p=replace(p,gamma=chosen.gamma)
        elif method=='clahe':p=replace(p,clahe_clip=chosen.clahe_clip,clahe_grid=chosen.clahe_grid)
        elif method=='sauvola':p=replace(p,sauvola_window=chosen.sauvola_window,sauvola_k=chosen.sauvola_k)
        else:p=chosen
    save_json(ROOT/'configs/frozen.json',{'parameters':asdict(p),
        'manifest_sha256':hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest(),
        'selection':'development decode rate, then balanced pixel error, then candidate index',
        'created':datetime.now().isoformat(),'development_qr_count':len({r['qr_id'] for r in records}),
        'algorithm':'pattern_guided_selection_v2',
        'code_sha256':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                       for f in (ROOT/'qrshadow').glob('*.py')}})


if __name__=='__main__':
    run()
