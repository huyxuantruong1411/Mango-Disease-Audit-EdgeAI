"""Generate every raster asset that the HTML figures need, using the REAL repo code
(src/mango_edge_cv) on SYNTHETIC illustrative leaves.  Run from anywhere:

    python tools/assets.py --repo /path/to/Mango-Disease-Audit-EdgeAI
"""
from __future__ import annotations
import argparse, sys, json
from pathlib import Path
import numpy as np, cv2
from synth import make_leaf

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=None, help="repo root containing src/mango_edge_cv (auto-detected when the pack sits inside the repo)")
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "src_html" / "assets"))
args = ap.parse_args()
def _find_repo():
    if args.repo:
        return Path(args.repo)
    for p in Path(__file__).resolve().parents:
        if (p / "src" / "mango_edge_cv").is_dir():
            return p
    raise SystemExit("Cannot find the repo root; pass --repo /path/to/Mango-Disease-Audit-EdgeAI")
REPO = _find_repo()
sys.path.insert(0, str(REPO / "src"))
from mango_edge_cv.audit import compute_phash_and_hsv_signature
from mango_edge_cv.preprocessing import (segment_plant_organ_roi, _estimate_noise_sigma_mad, _usable_foreground_mask,
    apply_adaptive_quality_preprocessing, canonicalize_leaf_organ_image)
from mango_edge_cv.features import _lbp_code, _LBP_RIU2_LUT, compute_hog_128, extract_fast_all_branches

OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
META = {}

def save(name, rgb, scale=1, interp=cv2.INTER_NEAREST):
    a = np.asarray(rgb)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    if scale != 1:
        a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=interp)
    cv2.imwrite(str(OUT / f"{name}.png"), cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2BGR))

def std256(img, ratio=0.88):
    h, w = img.shape[:2]
    ch, cw = int(h * ratio), int(w * ratio)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (256, 256), interpolation=cv2.INTER_AREA)

def cmap(gray01, cm=cv2.COLORMAP_VIRIDIS):
    g = np.clip(gray01 * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(g, cm), cv2.COLOR_BGR2RGB)

# ------------------------------------------------------------------ leaves
leaf = make_leaf("anthracnose", seed=7)                  # 240x320 raw
leaf_b = make_leaf("anthracnose", seed=7, angle=8.0)     # identical content, will be perturbed
healthy = make_leaf("healthy", seed=8)
mildew = make_leaf("mildew", seed=9)
sooty = make_leaf("sooty", seed=10)
dieback = make_leaf("dieback", seed=11)
for n, im in [("leaf_anth", leaf), ("leaf_healthy", healthy), ("leaf_mildew", mildew), ("leaf_sooty", sooty), ("leaf_dieback", dieback)]:
    save(n, im)

s256 = std256(leaf); save("leaf_std256", s256)

# ------------------------------------------------------------------ pHash walkthrough
def phash_steps(img_rgb):
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    g32 = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(g32)
    low = dct[:8, :8]
    med = float(np.median(low[1:, 1:]))
    bits = (low > med).astype(np.int8)
    return g32, dct, low, med, bits

g32, dct, low, med, bits = phash_steps(leaf)
b1, h1 = compute_phash_and_hsv_signature(cv2.cvtColor(leaf, cv2.COLOR_RGB2BGR))
def hs_hist(h):
    return h.reshape(12, 8)
def crop60(img):
    h, w = img.shape[:2]
    return img[int(h * .2):int(h * .8), int(w * .2):int(w * .8)]
save("ph_gray32", g32.astype(np.uint8), 8)
lowv = np.abs(low); lowv[0, 0] = 0
save("ph_dct8", cmap(np.log1p(lowv) / np.log1p(lowv.max())), 24)
# near-duplicate variants of the SAME synthetic leaf (+ one different leaf)
variants = {}
variants["A"] = leaf
variants["B"] = cv2.GaussianBlur(np.clip(leaf.astype(np.float32) * 1.05 + 4, 0, 255).astype(np.uint8), (3, 3), 0.6)
variants["C"] = np.ascontiguousarray(np.rot90(leaf))
variants["D"] = cv2.warpAffine(leaf, cv2.getRotationMatrix2D((160, 120), 0, 1.06), (320, 240), borderMode=cv2.BORDER_REPLICATE)
variants["E"] = make_leaf("anthracnose", seed=12, angle=-32, shift=(10, -12), scale=1.0)
vrows = []
for kx, im in variants.items():
    save(f"var_{kx}", im)
    b_, h_ = compute_phash_and_hsv_signature(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    g32_, _, low_, med_, bits_ = phash_steps(im)
    assert (b_ == bits_.flatten()).all(), "local phash differs from repo"
    vrows.append(dict(k=kx, bits=b_.tolist(), ham=int((b_ != b1).sum()) if kx != "A" else 0,
                      cos=float(h_ @ h1) if kx != "A" else 1.0, hs=h_.tolist()))
    if kx in ("A", "B", "C", "D", "E"):
        save(f"hs_{kx}", cmap(hs_hist(h_).T / (hs_hist(h_).max() + 1e-9), cv2.COLORMAP_MAGMA), 22)
        save(f"crop60_{kx}", crop60(im))
    save(f"ph_gray32_{kx}", cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA), 6)
META["variants"] = vrows
META["phash"] = dict(median=med, low=np.round(low, 0).tolist(), bits_a=bits.flatten().tolist())
# ------------------------------------------------------------------ segmentation
fg, bg, mask = segment_plant_organ_roi(s256)
hsv = cv2.cvtColor(s256, cv2.COLOR_RGB2HSV); lab = cv2.cvtColor(s256, cv2.COLOR_RGB2LAB)
S = hsv[..., 1].astype(np.float32); V = hsv[..., 2]
a_ = lab[..., 1].astype(np.float32) - 128; b_ = lab[..., 2].astype(np.float32) - 128
chroma = np.sqrt(a_ ** 2 + b_ ** 2)
score = np.clip(0.60 * S + 1.25 * chroma, 0, 255).astype(np.uint8)
otsu_t, raw_mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
studio = ((V > 230) & (S < 28)) | (V < 15)
m1 = raw_mask.copy(); m1[studio] = 0
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
m2 = cv2.morphologyEx(m1, cv2.MORPH_CLOSE, k, iterations=2)
m3 = cv2.morphologyEx(m2, cv2.MORPH_OPEN, k, iterations=1)
save("seg_S", cmap(S / 255, cv2.COLORMAP_VIRIDIS)); save("seg_C", cmap(np.clip(chroma / 100, 0, 1), cv2.COLORMAP_VIRIDIS))
save("seg_score", cmap(score / 255.0, cv2.COLORMAP_VIRIDIS))
save("seg_otsu", raw_mask); save("seg_m1", m1); save("seg_m2", m2); save("seg_m3", m3); save("seg_final", mask)
hist = np.bincount(score.ravel(), minlength=256)
META["seg"] = dict(otsu=float(otsu_t), hist=hist.tolist(), area_frac=float((mask > 0).mean()))
ov = s256.copy(); cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(ov, cs, -1, (16, 185, 129), 2); save("seg_overlay", ov)
save("seg_fg", fg)

# ------------------------------------------------------------------ noise / quality gate
def add_noise(img, sigma, seed=0):
    r = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + r.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
gate = {}
for sg in [0, 5, 10, 20]:
    im = add_noise(s256, sg, 3) if sg else s256
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    mk = _usable_foreground_mask(im, None)
    est = _estimate_noise_sigma_mad(gray, mk)
    act = "none" if est < 5.5 else ("gauss" if est < 10 else "median+gauss")
    out = apply_adaptive_quality_preprocessing(im)
    gate[sg] = dict(est=est, act=act)
    save(f"noise_in_{sg}", im); save(f"noise_out_{sg}", out)
    sm = cv2.medianBlur(gray, 3)
    res = gray.astype(np.float32) - sm.astype(np.float32)
    save(f"noise_res_{sg}", cmap(np.clip(np.abs(res) / 12, 0, 1), cv2.COLORMAP_INFERNO))
META["noise"] = gate
# glare
gl = s256.copy().astype(np.float32)
yy, xx = np.mgrid[0:256, 0:256]
for (cx, cy, r) in [(118, 128, 24), (152, 116, 13)]:
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2); w_ = np.clip(1.8 * (1 - d / r), 0, 1)
    gl = gl * (1 - w_[..., None]) + np.array([252, 251, 221]) * w_[..., None]
gl = gl.astype(np.uint8)
mkg = _usable_foreground_mask(gl, None)
glo = apply_adaptive_quality_preprocessing(gl)
hsvg = cv2.cvtColor(gl, cv2.COLOR_RGB2HSV)
hh, ww = 256, 256
y0, y1, x0, x1 = int(.14*hh), int(.86*hh), int(.14*ww), int(.86*ww)
cand = (hsvg[..., 2] > 238) & (hsvg[..., 1] < 38)
cv_ = (mkg[y0:y1, x0:x1] > 0)
gmask = np.zeros((hh, ww), bool); gmask[y0:y1, x0:x1] = cand[y0:y1, x0:x1] & cv_
META["glare"] = dict(ratio=float(gmask.sum() / max(1, cv_.sum())), pixels=int(gmask.sum()))
save("glare_in", gl); save("glare_out", glo); save("glare_mask", (gmask * 255).astype(np.uint8))
# low contrast
lc = np.clip((s256.astype(np.float32) - 128) * 0.55 + 128, 0, 255).astype(np.uint8)
mkl = _usable_foreground_mask(lc, None)
lco = apply_adaptive_quality_preprocessing(lc)
labl = cv2.cvtColor(lc, cv2.COLOR_RGB2LAB)[..., 0][mkl > 0].astype(np.float32)
p5, p95 = np.percentile(labl, [5, 95])
META["contrast"] = dict(std=float(labl.std()), span=float(p95 - p5))
save("contrast_in", lc); save("contrast_out", lco)

# ------------------------------------------------------------------ features
proc = apply_adaptive_quality_preprocessing(s256, foreground_mask=mask)
img128 = cv2.resize(proc, (128, 128), interpolation=cv2.INTER_AREA)
save("proc256", proc); save("img128", img128, 2)
gray128 = cv2.cvtColor(img128, cv2.COLOR_RGB2GRAY)
code = _lbp_code(gray128); lbp = _LBP_RIU2_LUT[code]
save("lbp_map", cmap(lbp / 9.0, cv2.COLORMAP_TURBO), 2)
save("gray128", gray128, 2)
gx = cv2.Sobel(gray128.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(gray128.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
mag = cv2.magnitude(gx, gy)
save("sobel_mag", cmap(np.clip(mag / np.percentile(mag, 99), 0, 1), cv2.COLORMAP_MAGMA), 2)
# HOG visualisation: 16x16 cell, 9 bins (hard binning, only for drawing)
ang = np.mod(cv2.phase(gx, gy, angleInDegrees=True), 180.0)
cells = np.zeros((8, 8, 9), np.float32)
for cy in range(8):
    for cx in range(8):
        a = ang[cy * 16:(cy + 1) * 16, cx * 16:(cx + 1) * 16].ravel(); m_ = mag[cy * 16:(cy + 1) * 16, cx * 16:(cx + 1) * 16].ravel()
        cells[cy, cx] = np.bincount((a // 20).astype(int) % 9, weights=m_, minlength=9)
META["hog_cells"] = (cells / (cells.max() + 1e-9)).round(3).tolist()
hog = compute_hog_128(gray128)
META["hog_len"] = int(hog.size)
# raw branch dimensions
br = extract_fast_all_branches(proc)
META["branches"] = {n: int(v.size) for n, v in zip(["hsv", "lab", "lbp", "patch5", "hog", "q", "mgct"], br)}
META["lbp28"] = br[2].round(4).tolist()
META["q7"] = br[5].round(4).tolist()
META["hsv_hist_h"] = br[0][:16].round(4).tolist()
META["hog_head"] = br[4][:36].round(4).tolist()

# ------------------------------------------------------------------ canonical pose
def canon_demo(img_rgb):
    ys, xs = np.nonzero(mask_of(img_rgb) > 0)
    return ys, xs
def mask_of(im):
    _, _, m = segment_plant_organ_roi(im); return m
rot_imgs = {}
for ang_deg in [0, 35, 80]:
    big = make_leaf("anthracnose", size=(256, 256), angle=ang_deg, seed=7, scale=1.0)
    rot_imgs[ang_deg] = big
    save(f"pose_in_{ang_deg}", big)
    m = mask_of(big); ys, xs = np.nonzero(m > 0)
    pts = np.stack([xs, ys], 1).astype(np.float64); mu = pts.mean(0); cov = np.cov((pts - mu).T)
    w, v = np.linalg.eigh(cov); principal = v[:, np.argmax(w)]
    try:
        res = canonicalize_leaf_organ_image(big)
        out = res[0] if isinstance(res, (tuple, list)) else res
        out = np.asarray(out)
        if out.ndim == 3 and out.shape[2] == 3:
            save(f"pose_out_{ang_deg}", out)
    except Exception as e:
        print("canonicalize failed", ang_deg, repr(e))
    META.setdefault("pose", {})[str(ang_deg)] = dict(mu=mu.tolist(), cov=cov.tolist(), eig=w.tolist(), vec=principal.tolist(),
                                                   angle=float(np.degrees(np.arctan2(principal[1], principal[0]))))
    save(f"pose_mask_{ang_deg}", m)

json.dump(META, open(OUT / "meta.json", "w"), indent=1)
print("assets written:", len(list(OUT.glob("*.png"))), "png ->", OUT)
print([(v['k'], v['ham'], round(v['cos'],4)) for v in META['variants']], META['branches'])
