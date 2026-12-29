import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import PurePosixPath
from zipfile import ZipFile
import numpy as np
from qrshadow.data import conditions, make_qr, degrade
from qrshadow.experiment import read_rows
from qrshadow.files import ROOT, load_json, read_image
from qrshadow.methods import METHODS, Parameters, decode
from qrshadow.structure import select_candidate


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dataset():
    rows = load_json(ROOT/'data/manifest.json')
    require(len(rows) == 1220, 'manifest count')
    identities = {}
    seen = set()
    for r in rows:
        require(r['image'] not in seen, 'duplicate image')
        seen.add(r['image'])
        identities.setdefault(r['qr_id'], []).append(r)
    require(Counter(r[0]['split'] for r in identities.values()) == {'dev':20, 'test':60}, 'split counts')
    texts = {s:{r['payload'] for r in rows if r['split']==s} for s in ('dev','test')}
    require(len(texts['dev'])==20 and len(texts['test'])==60 and not texts['dev'] & texts['test'], 'payload overlap')
    pixel_hashes = {'dev':set(), 'test':set()}
    for qr_id, group in identities.items():
        first = group[0]
        split = first['split']
        index = int(qr_id.rsplit('_', 1)[1])
        seed = (1729 if split=='dev' else 60211) + 101*index
        clean, payload, version = make_qr(np.random.default_rng(seed), index)
        require(all(r['split']==split and r['seed']==seed and r['payload']==payload and r['version']==version and r['clean']==first['clean'] for r in group), qr_id+' identity')
        require({(r['family'], r['level']) for r in group} == set(conditions(split)), qr_id+' conditions')
        require(np.array_equal(clean, read_image(ROOT/first['clean'])), qr_id+' clean pixels')
        pixel_hashes[split].add(hashlib.sha256(clean.tobytes()).hexdigest())
        for r in group:
            key = f"{qr_id}/{r['family']}/{r['level']}"
            case_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')
            require(r['case_seed']==case_seed, r['image']+' seed')
            image = degrade(clean, r['family'], r['level'], np.random.default_rng(case_seed))
            require(np.array_equal(image, read_image(ROOT/r['image'])), r['image']+' pixels')
    require(not pixel_hashes['dev'] & pixel_hashes['test'], 'clean pixel overlap')
    expected = seen | {r['clean'] for r in rows}
    actual = {p.relative_to(ROOT).as_posix() for p in (ROOT/'data').rglob('*.png')}
    require(actual==expected and len(actual)==1300, 'PNG file inventory')
    return '1300幅图片逐像素重建一致；20/60个码身份、文本及清晰图无交叉'


def statistics():
    rows = read_rows(ROOT/'results/test/per_image.csv')
    truth = {r['image']:r for r in load_json(ROOT/'data/manifest.json') if r['split']=='test'}
    require(len(rows)==8640 and {(r['image'],r['method']) for r in rows}=={(p,m) for p in truth for m in METHODS}, 'result inventory')
    for r in rows:
        t = truth[r['image']]
        require(int(r['success'])==int(r['decoded']==t['payload']), 'success label')
        require(int(r['wrong'])==int(bool(r['decoded']) and r['decoded']!=t['payload']), 'wrong label')
        require(all(str(r[k])==str(t[k]) for k in ('qr_id','family','level')), 'result metadata')
    ids = sorted({r['qr_id'] for r in rows})
    groups = {(m,g):[] for m in METHODS for g in ids}
    for r in rows:
        groups[r['method'],r['qr_id']].append(int(r['success']))
    matrix = np.array([[np.mean(groups[m,g]) for g in ids] for m in METHODS])
    bootstrap = np.random.default_rng(91027).integers(0,len(ids),(2000,len(ids)))
    samples = matrix[:,bootstrap].mean(axis=2)
    summary = load_json(ROOT/'results/test/summary.json')
    for s in summary['summary']:
        i = METHODS.index(s['method'])
        expected = [matrix[i].mean(), *np.quantile(samples[i],[.025,.975])]
        require(np.allclose(expected,[s['success_rate'],s['ci_low'],s['ci_high']],rtol=0,atol=1e-12), s['method']+' interval')
    main = METHODS.index('proposed')
    outcomes = {(r['image'],r['method']):int(r['success']) for r in rows}
    for p in summary['paired']:
        i = METHODS.index(p['baseline'])
        diff = samples[main]-samples[i]
        require(np.allclose([matrix[main].mean()-matrix[i].mean(),*np.quantile(diff,[.025,.975])],[p['difference'],p['ci_low'],p['ci_high']],rtol=0,atol=1e-12), 'paired interval')
        for name, sign in (('rescued',1),('harmed',-1)):
            require(p[name]==sum(outcomes[k,'proposed']-outcomes[k,p['baseline']]==sign for k in truth),name)
    d = load_json(ROOT/'results/diagnostics/summary.json')
    union = sum(any(outcomes[k,m] for m in ('raw','global_norm','sauvola','local_norm')) for k in truth)
    selected = sum(outcomes[k,'proposed'] for k in truth)
    require((union,selected,union-selected,len(truth)-union)==(d['union_correct'],d['selected_correct'],d['selection_miss'],d['all_failed']), 'diagnostic decomposition')
    frozen = load_json(ROOT/'configs/frozen.json')
    require(hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest()==frozen['manifest_sha256'], 'frozen manifest')
    for name, digest in load_json(ROOT/'results/test/completed.json')['source_sha256'].items():
        require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, 'source changed: '+name)
    return '8640条记录、2000次按码配对重采样、恢复/损害和选择损失均一致'


def package():
    manifest = load_json(ROOT/'release/manifest.json')
    for name, info in manifest.items():
        path = ROOT/'release'/name
        require(hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256'] and path.stat().st_size==info['bytes'], name+' digest')
        with ZipFile(path) as z:
            require(z.testzip() is None, name+' CRC')
            require(sum(p.endswith('.png') for p in z.namelist())==1300, name+' image inventory')
            if name=='项目代码与数据_本地备份.zip':
                require({'check_project.py','README.md','.run/项目检查.run.xml','configs/frozen.json','results/test/per_image.csv'}.issubset(z.namelist()), 'required code members')
            for member in z.namelist():
                p = PurePosixPath(member)
                require(not p.is_absolute() and '..' not in p.parts, 'archive path')
                require(not any(x in p.parts for x in ('.venv','.idea','__pycache__','archive','paper')), 'private/unneeded member')
                local = ROOT/member
                if member not in ('configs/project.json','results/test/completed.json'):
                    require(local.is_file() and local.read_bytes()==z.read(member), 'stale package: '+member)
            if 'configs/project.json' in z.namelist():
                p = json.loads(z.read('configs/project.json'))
                require(all(p.get(k) is None for k in ('author','student_id','teacher','major','class_name')), 'personal fields')
    return '两个备份包摘要、CRC及文件内容一致，不含个人封皮或虚拟环境'


def smoke():
    cases = load_json(ROOT/'results/test/case_index.json')
    rows = {(r['image'],r['method']):r for r in read_rows(ROOT/'results/test/per_image.csv')}
    p = Parameters(**load_json(ROOT/'configs/frozen.json')['parameters'])
    for category in ('rescued','harmed','failed'):
        path = sorted(cases[category])[0]
        output, label = select_candidate(read_image(ROOT/path),p)
        require(label==rows[path,'proposed']['selected'] and decode(output)==rows[path,'proposed']['decoded'], category+' replay')
    return '恢复、损害、失败各1幅重放，与正式记录相同'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--strict',action='store_true')
    parser.add_argument('--archives',action='store_true',help='另行核验本地备份')
    args = parser.parse_args()
    checks = []
    for label, fn in (('数据完整性',dataset),('统计及源码',statistics),('少量重放',smoke)):
        try:
            checks.append({'item':label,'status':'PASS','detail':fn()})
        except Exception as e:
            checks.append({'item':label,'status':'FAIL','detail':str(e)})
    if args.archives:
        package()
        print('本地备份校验通过')
    project = load_json(ROOT/'configs/project.json')
    for key, label in (('author','姓名'),('student_id','学号'),('teacher','教师'),('major','专业'),('class_name','班级')):
        checks.append({'item':label,'status':'PASS' if project.get(key) else 'PENDING','detail':'已填写' if project.get(key) else '待本人提供'})
    report = {'time':datetime.now().isoformat(timespec='seconds'),'checks':checks,
              'technical_pass':not any(c['status']=='FAIL' for c in checks),
              'ready_to_submit':all(c['status']=='PASS' for c in checks)}
    target = ROOT/'results/review';target.mkdir(exist_ok=True)
    (target/'preflight.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    for c in checks:
        print(f"{c['status']:7} {c['item']}: {c['detail']}")
    print('本检查不代替论文内容及排版核验。')
    return 1 if not report['technical_pass'] else (2 if args.strict and not report['ready_to_submit'] else 0)


if __name__=='__main__':
    sys.exit(main())
