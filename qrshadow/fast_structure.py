import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .methods import compensate, sauvola


RATIO = np.array([1, 1, 3, 1, 1], dtype=float)


def line_support(binary):
    lines = binary[::2]
    height, width = lines.shape
    if not height or not width:
        return 0.0

    boundaries = np.ones((height, width + 1), dtype=bool)
    boundaries[:, 1:-1] = lines[:, 1:] != lines[:, :-1]
    rows, columns = np.nonzero(boundaries)
    if len(rows) < 6:
        return 0.0
    starts = np.flatnonzero(rows[:-5] == rows[5:])
    starts = starts[lines[rows[starts], columns[starts]]]
    runs = sliding_window_view(np.diff(columns), 5)[starts].astype(float)
    units = runs.sum(axis=1) / 7
    valid = units >= 1.5
    starts, runs, units = starts[valid], runs[valid], units[valid]
    errors = np.mean(np.abs(runs / units[:, None] - RATIO) / RATIO, axis=1)
    valid = errors < 0.35
    best = np.zeros(height)
    np.maximum.at(best, rows[starts[valid]], (1 - errors[valid] / 0.35) / units[valid])
    return float(np.cumsum(best)[-1])


def pattern_score(gray):
    if max(gray.shape) > 256:
        scale = 256 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    black = gray < 128
    h, w = gray.shape
    cut_h, cut_w = int(h * 0.46), int(w * 0.46)
    regions = [black[:cut_h, :cut_w], black[:cut_h, -cut_w:], black[-cut_h:, :cut_w]]
    support = [np.sqrt(line_support(region) * line_support(region.T)) for region in regions]
    return float(min(support) + 0.2 * np.mean(support))


def score_candidates(gray, parameters):
    candidates = {
        "raw": gray,
        "global": compensate(gray, parameters, local=False),
        "sauvola": sauvola(gray, parameters.sauvola_window, parameters.sauvola_k),
        "local": compensate(gray, parameters),
    }
    scores = {name: pattern_score(image) for name, image in candidates.items()}
    return candidates, scores
