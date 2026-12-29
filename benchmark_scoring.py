from time import perf_counter_ns

import cv2
import numpy as np

from qrshadow.experiment import read_rows
from qrshadow.fast_structure import pattern_score as fast_score
from qrshadow.files import ROOT, load_json, read_image, save_json
from qrshadow.methods import Parameters, compensate, decode, sauvola
from qrshadow.structure import pattern_score


def timed_scores(score, images):
    start = perf_counter_ns()
    scores = [score(image) for image in images]
    return scores, (perf_counter_ns() - start) / 1_000_000


def run():
    cv2.setNumThreads(1)
    parameters = Parameters(**load_json(ROOT / 'configs/frozen.json')['parameters'])
    records = load_json(ROOT / 'data/manifest.json')
    original = {r['image']: r for r in read_rows(ROOT / 'results/test/per_image.csv')
                if r['method'] == 'proposed'}
    timings = {'dev': [], 'test': []}
    correct = 0
    for i, record in enumerate(records):
        gray = read_image(ROOT / record['image'])
        images = [gray, compensate(gray, parameters, local=False),
                  sauvola(gray, parameters.sauvola_window, parameters.sauvola_k),
                  compensate(gray, parameters)]
        if i == 0:
            timed_scores(pattern_score, images)
            timed_scores(fast_score, images)
        if i % 2 == 0:
            old, old_ms = timed_scores(pattern_score, images)
            new, new_ms = timed_scores(fast_score, images)
        else:
            new, new_ms = timed_scores(fast_score, images)
            old, old_ms = timed_scores(pattern_score, images)
        if new != old:
            raise ValueError(f"Score mismatch for {record['image']}: {old} != {new}")
        timings[record['split']].append((old_ms, new_ms))
        if record['split'] == 'test':
            index = int(np.argmax(new))
            label = ('raw', 'global', 'sauvola', 'local')[index]
            answer = decode(images[index])
            saved = original[record['image']]
            if (label, answer) != (saved['selected'], saved['decoded']):
                raise ValueError(f"Replay mismatch for {record['image']}")
            correct += int(answer == record['payload'])

    report = {'score_exact_match_images': len(records), 'test_replay_matches': len(timings['test']),
              'test_correct': correct, 'unit': 'ms for scoring four already generated candidates'}
    for split, values in timings.items():
        p50, p95 = np.percentile(values, [50, 95], axis=0)
        report[split] = {'images': len(values), 'original_median_ms': float(p50[0]),
                         'vectorized_median_ms': float(p50[1]), 'original_p95_ms': float(p95[0]),
                         'vectorized_p95_ms': float(p95[1]),
                         'median_speedup': float(p50[0] / p50[1])}
    save_json(ROOT / 'results/diagnostics/scoring_benchmark.json', report)
    for key, value in report.items():
        print(key, value)


if __name__ == '__main__':
    run()
