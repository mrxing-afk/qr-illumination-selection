import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from qrshadow.files import ROOT, load_json, save_json, read_image
from qrshadow.methods import Parameters, compensate, sauvola
from qrshadow.structure import pattern_score

BANK = ('raw', 'global_norm', 'sauvola', 'local_norm')
NAMES = ('raw', 'global', 'sauvola', 'local')


def bank_images(gray, p):
    return [gray, compensate(gray, p, local=False), sauvola(gray, p.sauvola_window, p.sauvola_k), compensate(gray, p)]


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    cv2.setNumThreads(1)
    output = ROOT / 'results/diagnostics'
    output.mkdir(parents=True, exist_ok=True)
    result_file = ROOT / 'results/test/per_image.csv'
    with result_file.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    by_image = {}
    for r in rows:
        by_image.setdefault(r['image'], {})[r['method']] = r
    p = Parameters(**load_json(ROOT / 'configs/frozen.json')['parameters'])
    records, candidates, totals, unique = [], [], Counter(), Counter()
    for i, (path, methods) in enumerate(sorted(by_image.items())):
        gray = read_image(ROOT / path)
        scores = [pattern_score(im) for im in bank_images(gray, p)]
        pick = int(np.argmax(scores))
        assert NAMES[pick] == methods['proposed']['selected']
        success = [int(methods[m]['success']) for m in BANK]
        assert success[pick] == int(methods['proposed']['success'])
        available, actual = max(success), success[pick]
        category = 'selected_correct' if actual else 'selection_miss' if available else 'all_failed'
        order = np.sort(scores)
        margin = float((order[-1] - order[-2]) / max(order[-1], 1e-8))
        totals[category] += 1
        totals['available_rescues'] += int(not success[0] and available)
        if sum(success) == 1:
            unique[BANK[success.index(1)]] += 1
        first = methods['raw']
        records.append({'image': path, 'qr_id': first['qr_id'], 'family': first['family'], 'level': int(first['level']),
                        'selected': NAMES[pick], 'category': category, 'union_success': available,
                        'actual_success': actual, 'raw_success': success[0], 'score_margin': margin})
        for k, m in enumerate(BANK):
            candidates.append({'image': path, 'qr_id': first['qr_id'], 'candidate': m, 'score': scores[k],
                               'success': success[k], 'selected': int(k == pick), 'bpe': float(methods[m]['bpe'])})
        if (i + 1) % 120 == 0:
            print(f'Candidate diagnostics: {i+1}/{len(by_image)}', flush=True)
    assert len(records) == 960
    selected_stats = []
    for name in NAMES:
        group = [r for r in records if r['selected'] == name]
        selected_stats.append({'candidate': name, 'chosen': len(group),
                               'correct': sum(r['actual_success'] for r in group),
                               'avoidable_miss': sum(r['category'] == 'selection_miss' for r in group),
                               'all_failed': sum(r['category'] == 'all_failed' for r in group)})
    bins = []
    for lo, hi in ((0, .1), (.1, .3), (.3, .6), (.6, 1.000001)):
        group = [r for r in records if lo <= r['score_margin'] < hi]
        bins.append({'lower': lo, 'upper': min(hi, 1), 'n': len(group),
                     'correct': sum(r['actual_success'] for r in group),
                     'selection_miss': sum(r['category'] == 'selection_miss' for r in group)})
    timing = []
    dev = [r for r in load_json(ROOT/'data/manifest.json') if r['split'] == 'dev']
    for r in dev:
        gray = read_image(ROOT/r['image'])
        start = time.perf_counter()
        images = bank_images(gray, p)
        middle = time.perf_counter()
        [pattern_score(im) for im in images]
        end = time.perf_counter()
        timing.append({'image':r['image'], 'candidate_ms':(middle-start)*1000,
                       'scoring_ms':(end-middle)*1000, 'total_ms':(end-start)*1000})
    timing_summary = {k:float(np.mean([r[k] for r in timing])) for k in ('candidate_ms','scoring_ms','total_ms')}
    result = {'n':len(records), 'selected_correct':totals['selected_correct'],
              'selection_miss':totals['selection_miss'], 'all_failed':totals['all_failed'],
              'union_correct':sum(r['union_success'] for r in records),
              'available_rescues':totals['available_rescues'], 'unique_candidate_success':dict(unique),
              'selected_groups':selected_stats, 'margin_bins':bins, 'development_profile_mean_ms':timing_summary,
              'test_csv_sha256':hashlib.sha256(result_file.read_bytes()).hexdigest(),
              'interpretation':'Union uses known outcomes for diagnosis only; it is not an executable method or an additional test result.'}
    write_csv(output/'per_image.csv', records)
    write_csv(output/'candidate_scores.csv', candidates)
    write_csv(output/'selected_groups.csv', selected_stats)
    write_csv(output/'margin_bins.csv', bins)
    write_csv(output/'development_timing.csv', timing)
    save_json(output/'summary.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    run()
