import cv2
import numpy as np


def line_support(binary):
    scores = []
    for line in binary[::2]:
        bounds = np.r_[0, np.flatnonzero(line[1:] != line[:-1]) + 1, len(line)]
        lengths = np.diff(bounds)
        best = 0.0
        for start in range(len(lengths) - 4):
            if not line[bounds[start]]:
                continue
            run = lengths[start:start + 5].astype(float)
            unit = run.sum() / 7
            if unit < 1.5:
                continue
            error = np.mean(np.abs(run / unit - np.array([1, 1, 3, 1, 1])) / np.array([1, 1, 3, 1, 1]))
            if error < 0.35:
                best = max(best, (1 - error / 0.35) / unit)
        scores.append(best)
    return float(sum(scores))


def pattern_score(gray):
    if max(gray.shape) > 256:
        scale = 256 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    black = gray < 128
    h, w = gray.shape
    cut_h, cut_w = int(h * 0.46), int(w * 0.46)
    regions = [black[:cut_h, :cut_w], black[:cut_h, -cut_w:], black[-cut_h:, :cut_w]]
    support = [np.sqrt(line_support(r) * line_support(r.T)) for r in regions]
    return float(min(support) + 0.2 * np.mean(support))


def select_candidate(gray, parameters, use_local=True, guarded=True, use_score=True):
    from .methods import compensate, sauvola
    candidates = [("raw", gray), ("global", compensate(gray, parameters, local=False, guarded=guarded)),
                  ("sauvola", sauvola(gray, parameters.sauvola_window, parameters.sauvola_k))]
    if use_local:
        candidates.append(("local", compensate(gray, parameters, guarded=guarded)))
    if not use_score:
        return candidates[-1][1], candidates[-1][0]
    scores = [pattern_score(image) for _, image in candidates]
    index = int(np.argmax(scores))
    return candidates[index][1], candidates[index][0]
