import hashlib
import io
import string
import cv2
import numpy as np
import qrcode
from .files import ROOT, save_json, write_image


def conditions(split):
    cases = [("clean", 0)]
    cases += [(family, level) for family in ("dim", "linear", "spot", "step") for level in (1, 2, 3)]
    if split == "test":
        cases += [("wave", level) for level in (1, 2, 3)]
    return cases


def make_qr(rng, number):
    size = (10, 24, 42, 70)[number % 4]
    payload = "".join(rng.choice(list(string.ascii_uppercase + string.digits), size=size))
    code = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M,
                         box_size=(5, 6, 7)[number % 3], border=5,
                         mask_pattern=int(rng.integers(0, 8)))
    code.add_data(payload, optimize=0)
    code.make(fit=True)
    image = np.asarray(code.make_image().convert("L"))
    image = np.where(image < 128, 18, 238).astype(np.uint8)
    return image, payload, code.version


def degrade(image, family, level, rng):
    image = image.astype(np.float32) / 255
    h, w = image.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x /= max(w - 1, 1)
    y /= max(h - 1, 1)
    if family == "clean":
        return np.rint(image * 255).astype(np.uint8)
    floor = (0.22, 0.10, 0.045)[level - 1]
    angle = rng.uniform(-np.pi, np.pi)
    axis = x * np.cos(angle) + y * np.sin(angle)
    axis = (axis - axis.min()) / max(float(np.ptp(axis)), 1e-6)
    if family == "dim":
        light = np.full_like(image, (0.40, 0.20, 0.09)[level - 1])
    elif family == "linear":
        light = floor + (1 - floor) * axis ** (1.0 + level * 0.25)
    elif family == "spot":
        cx, cy = rng.uniform(0.3, 0.7, size=2)
        radius = rng.uniform(0.24, 0.38)
        light = 1 - (1 - floor) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius ** 2))
    elif family == "step":
        edge = rng.uniform(0.38, 0.62)
        light = floor + (1 - floor) / (1 + np.exp(-(axis - edge) / 0.018))
    elif family == "wave":
        wave = (np.sin(2 * np.pi * (1.1 * x + 0.7 * y) + rng.uniform(0, 2 * np.pi)) + 1) / 2
        light = floor + (1 - floor) * wave
    else:
        raise ValueError(family)
    noise = (0.004, 0.009, 0.016)[level - 1]
    result = image * light + rng.normal(0, noise, image.shape)
    return np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8)


def generate(dev_count=20, test_count=60):
    records = []
    for split, count, seed in [("dev", dev_count, 1729), ("test", test_count, 60211)]:
        for i in range(count):
            qr_id = f"{split}_{i:03d}"
            generation_seed = seed + i * 101
            rng = np.random.default_rng(generation_seed)
            image, payload, version = make_qr(rng, i)
            clean_path = f"data/clean/{qr_id}.png"
            write_image(ROOT / clean_path, image)
            for family, level in conditions(split):
                key = f"{qr_id}/{family}/{level}"
                case_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
                observed = degrade(image, family, level, np.random.default_rng(case_seed))
                file = f"data/{split}/{qr_id}_{family}_{level}.png"
                write_image(ROOT / file, observed)
                records.append({"qr_id": qr_id, "split": split, "family": family, "level": level,
                                "seed": generation_seed, "case_seed": case_seed, "payload": payload,
                                "version": version, "image": file, "clean": clean_path})
    save_json(ROOT / "data/manifest.json", records)
    return records
