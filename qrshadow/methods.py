from dataclasses import dataclass, asdict
import cv2
import numpy as np


@dataclass(frozen=True)
class Parameters:
    tile_fraction: float = 0.18
    low: float = 0.10
    high: float = 0.90
    noise_scale: float = 3.0
    min_span: float = 0.025
    gamma: float = 0.5
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    sauvola_window: int = 41
    sauvola_k: float = 0.2


def to_u8(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def noise_level(image):
    median = cv2.medianBlur(to_u8(image), 3).astype(np.float32) / 255
    return float(np.median(np.abs(image - median)) / 0.6745)


def local_bounds(image, p):
    h, w = image.shape
    tile = max(12, int(round(min(h, w) * p.tile_fraction)))
    nh, nw = (h + tile - 1) // tile, (w + tile - 1) // tile
    padded = cv2.copyMakeBorder(image, 0, nh * tile - h, 0, nw * tile - w, cv2.BORDER_REFLECT_101)
    patches = padded.reshape(nh, tile, nw, tile).transpose(0, 2, 1, 3).reshape(nh, nw, -1)
    low, high = np.quantile(patches, [p.low, p.high], axis=-1).astype(np.float32)
    low = cv2.resize(low, (nw * tile, nh * tile), interpolation=cv2.INTER_LINEAR)[:h, :w]
    high = cv2.resize(high, (nw * tile, nh * tile), interpolation=cv2.INTER_LINEAR)[:h, :w]
    return low, high


def compensate(gray, p, local=True, guarded=True):
    image = gray.astype(np.float32) / 255
    if local:
        low, high = local_bounds(image, p)
    else:
        low, high = np.quantile(image, [p.low, p.high]).astype(np.float32)
    span = np.maximum(high - low, 0)
    sigma = noise_level(image) if guarded else 0.0
    denominator = np.maximum(span, max(p.min_span, p.noise_scale * sigma))
    contrast = np.clip((image - low) / denominator, 0, 1)
    illumination = np.clip(image / np.maximum(high, p.min_span), 0, 1)
    if guarded:
        weight = np.clip((span - 2 * sigma) / np.maximum(span, p.min_span), 0, 1)
        result = weight * contrast + (1 - weight) * illumination
    else:
        result = contrast
    return to_u8(result)


def sauvola(gray, window=41, k=0.2):
    image = gray.astype(np.float32)
    mean = cv2.boxFilter(image, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    square = cv2.boxFilter(image ** 2, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(square - mean ** 2, 0))
    threshold = mean * (1 + k * (std / 128 - 1))
    return np.where(image > threshold, 255, 0).astype(np.uint8)


METHODS = ("raw", "gamma", "clahe", "sauvola", "global_norm", "local_norm", "proposed", "no_local", "no_guard")


def enhance(gray, name, p):
    if name == "raw":
        return gray.copy()
    if name == "gamma":
        return to_u8((gray.astype(np.float32) / 255) ** p.gamma)
    if name == "clahe":
        return cv2.createCLAHE(clipLimit=p.clahe_clip, tileGridSize=(p.clahe_grid, p.clahe_grid)).apply(gray)
    if name == "sauvola":
        return sauvola(gray, p.sauvola_window, p.sauvola_k)
    if name == "local_norm":
        return compensate(gray, p)
    if name == "global_norm":
        return compensate(gray, p, local=False)
    if name in ("proposed", "no_local", "no_guard"):
        from .structure import select_candidate
        return select_candidate(gray, p, use_local=name != "no_local", guarded=name != "no_guard")[0]
    raise ValueError(name)


def decode(gray):
    try:
        text, _, _ = cv2.QRCodeDetector().detectAndDecode(gray)
        return text
    except (cv2.error, UnicodeError):
        return ""
