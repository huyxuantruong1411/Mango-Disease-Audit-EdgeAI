"""Procedural *illustrative* mango-leaf generator.

The images are SYNTHETIC. They are NOT taken from MangoLeafBD or MLDID. They exist only so
that every algorithm in the repo (pHash, segmentation, MAD gate, LBP, HOG, ...) can be run on
a controlled picture and its *real intermediate outputs* can be drawn.
"""
from __future__ import annotations
import numpy as np, cv2

def _smooth_noise(h, w, scale, rng):
    small = rng.normal(0, 1, (max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

def make_leaf(kind="anthracnose", size=(240, 320), angle=8.0, seed=7, bg=(236, 239, 243),
              scale=1.12, shift=(0, 0), lesions=None):
    """Return RGB uint8 (h, w, 3). kind: healthy | anthracnose | mildew | sooty | dieback"""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = np.linspace(1.02, 0.95, h, dtype=np.float32)[:, None]
    bgimg = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        bgimg[..., c] = bg[c] * g
    bgimg += _smooth_noise(h, w, 40, rng)[..., None] * 1.6
    cx, cy = w / 2 + shift[0], h / 2 + shift[1]
    L, Wd = 0.43 * w * scale, 0.20 * h * scale
    th = np.deg2rad(angle)
    dx, dy = xx - cx, yy - cy
    u = dx * np.cos(th) + dy * np.sin(th)
    v = -dx * np.sin(th) + dy * np.cos(th)
    t = (u / L + 1) / 2
    inside_t = (t > 0) & (t < 1)
    tt = np.clip(t, 0, 1)
    half = Wd * (np.sin(np.pi * tt ** 0.72) ** 0.85) * (1 - 0.25 * tt)
    d = np.abs(v) / (half + 1e-3)
    mask = (d < 1) & inside_t
    mask |= (np.abs(v) < 2.2 * scale) & (t > -0.07) & (t <= 0.02)
    base = np.array([34, 112, 44], np.float32)
    light = np.array([92, 160, 62], np.float32)
    mix = np.clip(d, 0, 1)[..., None] ** 1.3
    leaf = base * (1 - mix) + light * mix
    leaf *= (0.92 + 0.10 * _smooth_noise(h, w, 18, rng))[..., None]
    midrib = (np.abs(v) < 1.6 * scale) & inside_t
    leaf[midrib] = [150, 170, 80]
    for k in np.linspace(0.12, 0.92, 11):
        for sgn in (-1, 1):
            vein = (np.abs((v * sgn) - (t - k) * L * 0.72) < 1.1 * scale) & (np.sign(v) == sgn) & (t > k) & (t < k + 0.26)
            vein &= d < 0.93
            leaf[vein] = leaf[vein] * 0.55 + np.array([158, 182, 92], np.float32) * 0.45
    if lesions is None:
        if kind == "anthracnose":
            lesions = [(0.30, 0.35, 12, "brown"), (0.55, -0.40, 17, "brown"), (0.72, 0.15, 11, "brown"),
                       (0.42, -0.10, 8, "brown"), (0.62, 0.50, 9, "brown"), (0.18, -0.30, 8, "brown"), (0.86, -0.05, 7, "brown")]
        elif kind == "mildew":
            lesions = [(0.35, 0.2, 26, "white"), (0.62, -0.25, 30, "white"), (0.78, 0.2, 18, "white")]
        elif kind == "sooty":
            lesions = [(0.4, 0.0, 34, "black"), (0.7, 0.1, 28, "black"), (0.25, -0.25, 22, "black")]
        elif kind == "dieback":
            lesions = [(0.88, 0.0, 40, "tan"), (0.8, 0.25, 22, "tan")]
        else:
            lesions = []
    for (tu, tv, r, typ) in lesions:
        pu = (tu * 2 - 1) * L
        pv = tv * Wd * 0.7
        px = cx + pu * np.cos(th) - pv * np.sin(th)
        py = cy + pu * np.sin(th) + pv * np.cos(th)
        r = r * scale
        dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        wob = 1 + 0.25 * _smooth_noise(h, w, 6, rng)
        core = np.exp(-(dist / (r * wob)) ** 2 * 1.6)
        halo = np.exp(-(dist / (r * 1.9 * wob)) ** 2 * 1.2)
        if typ == "brown":
            leaf = leaf * (1 - 0.55 * halo[..., None]) + np.array([200, 170, 60], np.float32) * 0.55 * halo[..., None]
            leaf = leaf * (1 - 0.92 * core[..., None]) + np.array([88, 52, 28], np.float32) * 0.92 * core[..., None]
        elif typ == "white":
            leaf = leaf * (1 - 0.82 * halo[..., None]) + np.array([228, 232, 226], np.float32) * 0.82 * halo[..., None]
        elif typ == "black":
            leaf = leaf * (1 - 0.88 * halo[..., None]) + np.array([30, 28, 26], np.float32) * 0.88 * halo[..., None]
        elif typ == "tan":
            leaf = leaf * (1 - 0.85 * halo[..., None]) + np.array([170, 128, 70], np.float32) * 0.85 * halo[..., None]
    sh = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 7)
    sh = np.roll(np.roll(sh, 5, axis=0), 4, axis=1)
    bgimg *= (1 - 0.18 * sh)[..., None]
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.9)[..., None]
    out = bgimg * (1 - soft) + leaf * soft
    out += rng.normal(0, 1.2, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)

if __name__ == "__main__":
    from PIL import Image
    ims = [make_leaf(k, seed=s) for k, s in [("anthracnose", 7), ("healthy", 8), ("mildew", 9), ("sooty", 10), ("dieback", 11)]]
    Image.fromarray(np.hstack(ims)).save("/tmp/synth_preview.png")
