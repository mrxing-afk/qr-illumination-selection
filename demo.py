import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from qrshadow.files import ROOT, read_image, write_image, load_json, save_json
from qrshadow.methods import Parameters, decode
from qrshadow.fast_structure import score_candidates


def run(path):
    cv2.setNumThreads(1)
    gray = read_image(path)
    p = Parameters(**load_json(ROOT / 'configs/frozen.json')['parameters'])
    candidates, scores = score_candidates(gray, p)
    selected = max(scores, key=scores.get)
    result = candidates[selected]
    output = ROOT / 'results/demo'
    output.mkdir(parents=True, exist_ok=True)
    write_image(output / 'input.png', gray)
    write_image(output / 'processed.png', result)
    gap = np.full((gray.shape[0], 16), 255, np.uint8)
    write_image(output / 'comparison.png', np.hstack([gray, gap, result]))
    report = {'image': str(path), 'selected': selected, 'input_score': scores['raw'],
              'output_score': scores[selected], 'direct_decode': decode(gray),
              'processed_decode': decode(result)}
    save_json(output / 'result.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'Comparison (left: input, right: processed): {output / "comparison.png"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image', nargs='?', type=Path, default=ROOT / 'data/test/test_000_spot_3.png')
    run(parser.parse_args().image)
