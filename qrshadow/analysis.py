import csv
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from .files import ROOT, load_json, read_image, save_json
from .methods import METHODS, Parameters, enhance
from .experiment import read_rows, score

LABELS = {"raw": "直接解码", "gamma": "Gamma", "clahe": "CLAHE", "sauvola": "Sauvola",
          "global_norm": "全局归一化", "local_norm": "固定局部补偿", "proposed": "结构评分方法",
          "no_local": "去掉局部候选", "no_guard": "去掉噪声保护"}
FAMILIES = {"clean": "清晰", "dim": "整体变暗", "linear": "渐变光照", "spot": "局部暗斑", "step": "阶跃阴影", "wave": "波纹光照"}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def setup_plot():
    from pathlib import Path
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})


def save_figure(fig, name):
    target = ROOT / "results/figures"
    target.mkdir(parents=True, exist_ok=True)
    fig.savefig(target / f"{name}.png", bbox_inches="tight")
    fig.savefig(target / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def summarize():
    rows = read_rows(ROOT / "results/test/per_image.csv")
    manifest = [r for r in load_json(ROOT / "data/manifest.json") if r['split'] == 'test']
    assert len(rows) == len(manifest) * len(METHODS)
    assert len({(r['image'], r['method']) for r in rows}) == len(rows)
    ids = sorted({r['qr_id'] for r in rows})
    groups = {m: {g: [] for g in ids} for m in METHODS}
    for r in rows:
        groups[r['method']][r['qr_id']].append(float(r['success']))
    matrix = np.array([[np.mean(groups[m][g]) for g in ids] for m in METHODS])
    bootstrap = np.random.default_rng(91027).integers(0, len(ids), (2000, len(ids)))
    samples = matrix[:, bootstrap].mean(axis=2)
    summary = []
    for i, method in enumerate(METHODS):
        subset = [r for r in rows if r['method'] == method]
        lo, hi = np.quantile(samples[i], [0.025, 0.975])
        summary.append({'method': method, 'label': LABELS[method], **score(subset), 'ci_low': float(lo), 'ci_high': float(hi)})
    by_family = []
    for family in FAMILIES:
        for method in METHODS:
            subset = [r for r in rows if r['method'] == method and r['family'] == family]
            by_family.append({'family': family, 'method': method, **score(subset)})
    paired = []
    main_index = METHODS.index('proposed')
    main = {r['image']: int(r['success']) for r in rows if r['method'] == 'proposed'}
    for method in METHODS:
        if method == 'proposed':
            continue
        other = {r['image']: int(r['success']) for r in rows if r['method'] == method}
        delta = samples[main_index] - samples[METHODS.index(method)]
        paired.append({'baseline': method, 'difference': float(np.mean(list(main.values())) - np.mean(list(other.values()))),
                       'ci_low': float(np.quantile(delta, .025)), 'ci_high': float(np.quantile(delta, .975)),
                       'rescued': sum(main[k] > other[k] for k in main), 'harmed': sum(main[k] < other[k] for k in main)})
    output = ROOT / 'results/test'
    write_csv(output/'summary.csv', summary)
    write_csv(output/'by_family.csv', by_family)
    write_csv(output/'paired.csv', paired)
    selection = Counter(r['selected'] for r in rows if r['method'] == 'proposed')
    save_json(output/'summary.json', {'summary': summary, 'by_family': by_family, 'paired': paired,
             'selection': dict(selection), 'qr_count': len(ids), 'image_count': len(manifest),
             'bootstrap': '2000 paired resamples of original QR identifiers, seed 91027',
             'parameters': load_json(ROOT/'configs/frozen.json')})
    setup_plot()
    colors = ['#8b959e' if m != 'proposed' else '#9c3736' for m in METHODS]
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    positions = np.arange(len(METHODS))
    rates = np.array([r['success_rate'] for r in summary])
    ax.barh(positions, rates*100, color=colors)
    ax.errorbar(rates*100, positions, xerr=np.array([[r['success_rate']-r['ci_low'] for r in summary],
                [r['ci_high']-r['success_rate'] for r in summary]])*100, fmt='none', color='#303030', capsize=2)
    ax.set_yticks(positions, [LABELS[m] for m in METHODS]);ax.invert_yaxis()
    ax.set(xlim=(0, 103), xlabel='正确解码率（%）')
    save_figure(fig,'overall')
    shown = ('raw','sauvola','local_norm','proposed')
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    x = np.arange(len(FAMILIES)); width=.19
    for i,m in enumerate(shown):
        values = [next(r['success_rate'] for r in by_family if r['method']==m and r['family']==f)*100 for f in FAMILIES]
        ax.bar(x+(i-1.5)*width,values,width,label=LABELS[m])
    ax.set_xticks(x,list(FAMILIES.values()),rotation=15);ax.set(ylabel='正确解码率（%）',ylim=(0,105));ax.legend(fontsize=7,ncol=2)
    save_figure(fig,'families')
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for m in shown:
        y=[]
        for level in (1,2,3):
            subset=[r for r in rows if r['method']==m and int(r['level'])==level]
            y.append(score(subset)['success_rate']*100)
        ax.plot([1,2,3],y,'o-',label=LABELS[m])
    ax.set(xticks=[1,2,3],xlabel='退化等级',ylabel='正确解码率（%）',ylim=(0,105));ax.legend(fontsize=7)
    save_figure(fig,'severity')
    params = Parameters(**load_json(ROOT/'configs/frozen.json')['parameters'])
    example = next(r for r in manifest if r['qr_id']=='test_000' and r['family']=='step' and r['level']==2)
    im = read_image(ROOT/example['image'])
    fig, axes = plt.subplots(1,4,figsize=(7.0,2.0))
    for ax, m in zip(axes,shown):
        ax.imshow(enhance(im,m,params),cmap='gray',vmin=0,vmax=255);ax.set_title(LABELS[m],fontsize=8);ax.axis('off')
    save_figure(fig,'example_fixed')
    by_image = {}
    for r in rows:
        by_image.setdefault(r['image'],{})[r['method']] = r
    failures = [p for p in sorted(by_image) if int(by_image[p]['proposed']['success'])==0]
    rescued = [p for p in sorted(by_image) if int(by_image[p]['raw']['success'])==0 and int(by_image[p]['proposed']['success'])==1]
    harmed = [p for p in sorted(by_image) if int(by_image[p]['raw']['success'])==1 and int(by_image[p]['proposed']['success'])==0]
    save_json(output/'case_index.json', {'rescued':rescued,'harmed':harmed,'failed':failures,
              'display_rule':'lexicographically first image in each nonempty category'})
    chosen = [(label, group[0]) for label,group in [('恢复成功',rescued),('处理后失败',harmed),('仍未成功',failures)] if group]
    fig,axes=plt.subplots(len(chosen),3,figsize=(5.4,1.85*len(chosen)),squeeze=False)
    for (label,path),row_axes in zip(chosen,axes):
        gray=read_image(ROOT/path)
        for ax,m in zip(row_axes,('raw','sauvola','proposed')):
            ax.imshow(enhance(gray,m,params),cmap='gray',vmin=0,vmax=255);ax.axis('off')
            ax.set_title(f"{label} / {LABELS[m]} / {int(by_image[path][m]['success'])}",fontsize=7)
    save_figure(fig,'cases')
    print('\nFinal test results',flush=True)
    for row in summary:
        print(f"{row['method']:12s}  {row['success_rate']:.4f}  median={row['median_ms']:.2f} ms",flush=True)
