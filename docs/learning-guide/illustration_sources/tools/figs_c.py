"""Batch C - compression, calibration, two-stage gate, metrics."""
from lib import *
import numpy as np, math
from scipy.stats import binomtest
FIGS = []

def _t3(prefix):
    t3 = table(3)
    r = t3[t3.iloc[:, 0].str.startswith(prefix)].iloc[0]
    return r

# =============================================================== F12 Block-PCA
def f12(lang):
    t = t_factory(lang)
    W = 1030
    # (A) energy share bars
    A = svg_open(W, 190)
    A += stext(0, 24, t("Phần “năng lượng” (tổng bình phương) mỗi khối đóng góp vào vector", "Share of the vector’s “energy” (sum of squares) per block"), 19, "#0f172a", 800)
    A += srect(560, 8, 16, 16, "#0f766e", "none", 3) + stext(582, 22, t("màu/kết cấu/chất lượng", "colour/texture/quality"), 16, "#0f172a", 700) + srect(800, 8, 16, 16, "#4338ca", "none", 3) + stext(822, 22, "HOG", 16, "#0f172a", 700)
    def bar(y, label, ct, hog, hcol="#4338ca"):
        tot = ct + hog; full = W - 330; wct = full * ct / tot; whog = full * hog / tot
        s = stext(0, y + 28, label, 19, "#0f172a", 700)
        s += srect(240, y, wct - 2, 42, "#0f766e", "none", 6) + srect(240 + wct, y, whog, 42, hcol, "none", 6)
        s += stext(240 + wct / 2, y + 28, f"{100*ct/tot:.1f}%", 20, "#fff", 800, "middle")
        if whog > 90: s += stext(240 + wct + whog / 2, y + 28, f"{100*hog/tot:.1f}%", 20, "#fff", 800, "middle")
        else: s += stext(240 + wct + whog + 10, y + 28, f"HOG {100*hog/tot:.1f}%", 20, hcol, 800)
        return s
    A += bar(46, t("Nối thẳng 2,003 chiều", "Raw concat, 2,003 D"), 239, 1764)
    ct, hg = 239.0, 64 * 0.45 ** 2
    A += bar(112, t("Block-PCA 303 chiều (≈)", "Block-PCA 303 D (≈)"), ct, hg)
    A += "</svg>"
    pa = card(t("① Vấn đề: HOG áp đảo về số lượng", "① Problem: HOG dominates by sheer count"), A +
              f'<p class="small muted" style="margin-top:6px">{t("Ước lượng: sau StandardScaler mỗi chiều có phương sai ≈ 1, nên khối càng nhiều chiều thì “năng lượng” càng lớn. Sau Block-PCA: HOG chỉ còn 64 chiều và RMS bị đưa về <b>0.45×</b> RMS của khối kia → ≈ 64×0.45² ≈ 13 so với 239.", "Estimate: after StandardScaler each dimension has variance ≈ 1, so the block with more dimensions carries more “energy”. After Block-PCA: HOG has only 64 dims and its RMS is set to <b>0.45×</b> that of the other block → ≈ 64×0.45² ≈ 13 versus 239.")}</p>', "red")
    # (B) flow
    def box(w, h, fill, stroke, txt, sub="", tc="#0f172a"):
        return (f'<div style="width:{w}px;min-height:{h}px;background:{fill};border:2.5px solid {stroke};border-radius:12px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:6px 8px;color:{tc}">'
                f'<div style="font-weight:800;font-size:20px;line-height:1.2">{txt}</div>' + (f'<div class="small" style="font-weight:600;line-height:1.2">{sub}</div>' if sub else "") + "</div>")
    flow = (f'<div class="row" style="align-items:center;justify-content:center;gap:10px">'
            f'{box(150, 150, "#ede9fe", "#6d28d9", "2,003 D", t("vector thô", "raw vector"))}{arrow("right","slate",32,t("tách","split"))}'
            f'<div class="col" style="gap:14px">'
            f'<div class="row" style="align-items:center;gap:10px">{box(150, 62, "#ccfbf1", "#0f766e", "239 D", t("màu/kết cấu/q", "colour/texture/q"))}{arrow("right","slate",28)}{box(170, 62, "#f1f5f9", "#475569", "StandardScaler")}{arrow("right","slate",28)}{box(126, 62, "#ccfbf1", "#0f766e", "239 D")}</div>'
            f'<div class="row" style="align-items:center;gap:10px">{box(150, 62, "#e0e7ff", "#4338ca", "1,764 D", "HOG")}{arrow("right","slate",28)}{box(170, 62, "#f1f5f9", "#475569", "StandardScaler")}{arrow("right","slate",28)}{box(126, 62, "#e0e7ff", "#4338ca", "PCA → 64")}{arrow("right","slate",28)}{box(112, 62, "#fef3c7", "#b45309", "× α")}</div></div>'
            f'{arrow("right","slate",32,t("ghép","concat"))}{box(130, 150, "#ede9fe", "#6d28d9", "303 D", "239 + 64")}</div>')
    alpha = eq("α = 0.45 × RMS(X<sub>239</sub>) / RMS(Z<sub>HOG</sub>) &nbsp;&nbsp; " + t("ví dụ: 0.45 × 1.00 / 3.20 = 0.14", "example: 0.45 × 1.00 / 3.20 = 0.14"), "violet")
    pb = card(t("② Cách Block-PCA làm", "② What Block-PCA does"), flow + alpha +
              f'<p class="small muted" style="margin-top:6px">{t("Scaler, PCA và α được <b>fit trên Train</b>; Val/Test/ảnh mới chỉ <b>transform</b>.", "Scaler, PCA and α are <b>fit on Train</b>; Val/Test/new images are only <b>transformed</b>.")}</p>', "violet")
    # (C) PCA toy
    rng = np.random.default_rng(3)
    pts = rng.normal(0, 1, (70, 2)) * np.array([1.9, 0.55]); th = math.radians(30)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]); pts = pts @ R.T
    sv = svg_open(430, 330)
    sv += srect(2, 2, 426, 326, "#fff", "#cbd5e1", 10)
    cx, cy, sc = 215, 165, 62
    for p in pts: sv += f'<circle cx="{cx+p[0]*sc*0.8:.1f}" cy="{cy-p[1]*sc*0.8:.1f}" r="5" fill="#60a5fa" stroke="#1d4ed8" stroke-width="1"/>'
    for ang, lab, col, L in [(30, "PC1", "#dc2626", 160), (120, "PC2", "#16a34a", 70)]:
        a = math.radians(ang)
        sv += sline(cx - L * math.cos(a) * .4, cy + L * math.sin(a) * .4, cx + L * math.cos(a), cy - L * math.sin(a), col, 5) + stext(cx + (L + 8) * math.cos(a), cy - (L + 8) * math.sin(a), lab, 20, col, 800)
    sv += "</svg>"
    pc = card(t("③ PCA trực giác (2 chiều giả lập)", "③ PCA intuition (toy 2-D data)"),
              f'<div class="col" style="gap:10px;align-items:center">{sv}<div style="font-size:19.5px">{t("PCA tìm các trục mới theo hướng dữ liệu <b>trải rộng nhất</b> (PC1), rồi vuông góc (PC2)…", "PCA finds new axes along the direction of <b>largest spread</b> (PC1), then perpendicular ones (PC2)…")}<p>{t("Giữ <b>64</b> trục đầu của HOG = giữ phần biến thiên chính, bỏ phần nhiễu nhỏ.", "Keeping the first <b>64</b> HOG axes = keep the main variation, drop small noisy directions.")}</p></div></div>', "blue")
    # (D) ablation bars
    items = [("M2", "HSV + LBP", _t3("M2.")), ("M4", t("+ HOG thô", "+ raw HOG"), _t3("M4.")), ("M9", t("Đủ 7 nhánh, thô", "All 7 branches, raw"), _t3("M9.")), ("M10", t("Đủ 7 nhánh + Block-PCA", "All 7 + Block-PCA"), _t3("M10."))]
    cols = ["#d97706", "#dc2626", "#7c3aed", "#15803d"]
    sd = svg_open(470, 4 * 62 + 8)
    for i, (mid, nm, r) in enumerate(items):
        y = i * 62 + 4; acc = float(r.iloc[3]); dims = int(r.iloc[1])
        sd += stext(0, y + 22, f"{mid} · {nm}", 18, "#0f172a", 800) + srect(0, y + 28, 370, 24, "#e2e8f0", "none", 5) + srect(0, y + 28, 370 * (acc - 60) / 40, 24, cols[i], "none", 5)
        sd += stext(8, y + 46, f"{dims:,} D", 16, "#fff", 800) + stext(378, y + 46, f"{acc:.2f}%", 20, cols[i], 800)
    sd += "</svg>"
    pd_ = card(t("④ Bằng chứng (Table 3): độ chính xác test, nhóm tách", "④ Evidence (Table 3): group-split test accuracy"), sd +
               f'<p class="small muted">{t("Trục bắt đầu từ 60%. Thêm HOG thô làm giảm; Block-PCA đưa về cao nhất. Lưu ý M2 (chỉ 80 D) đã đạt gần mức đó.", "Axis starts at 60%. Adding raw HOG hurts; Block-PCA brings it to the best value. Note that M2 (only 80 D) is already close.")}</p>', "green")
    foot = t("Code: <span class='mono'>models.BlockPCACompressor</span> (n_hog_pca = 64, hog_weight = 0.45). Biểu đồ ④: Table 3 (", "Code: <span class='mono'>models.BlockPCACompressor</span> (n_hog_pca = 64, hog_weight = 0.45). Chart ④: Table 3 (") + SNAPSHOT["name"] + t("). Panel ① là ước lượng minh họa dựa trên RMS, không phải số đo.", "). Panel ① is an RMS-based illustrative estimate, not a measurement.")
    return page(lang, t("Hình F12 · Nén đặc trưng", "Figure F12 · Feature compression"),
        t("Block-PCA: 2,003 → 303 chiều và vì sao cần", "Block-PCA: 2,003 → 303 dimensions, and why"),
        t("HOG chiếm 88% số chiều; nén riêng và cân năng lượng để không lấn át màu/kết cấu.", "HOG holds 88% of the dimensions; compress it alone and balance its energy so it does not drown colour/texture."),
        pa + '<div style="height:16px"></div>' + pb + '<div style="height:16px"></div>' + f'<div class="grid2">{pc}{pd_}</div>', foot)
FIGS.append(("F12", "block_pca_balance", f12, True))

# =============================================================== F13 temperature + ECE
def f13(lang):
    t = t_factory(lang)
    t4 = table(4)
    cls = ["Healthy", "Anthracnose", "Die_Back"]
    s = np.array([3.2, 1.1, 0.4])
    def sm(T): e = np.exp(s / T); return e / e.sum()
    Ts = [(2.0, "#94a3b8"), (1.0, "#2563eb"), (0.758, "#15803d")]
    sv = svg_open(520, 270)
    sv += stext(0, 20, t("Xác suất lớp đúng khi đổi nhiệt độ T", "Class probabilities as the temperature T changes"), 18, "#0f172a", 800)
    for gi, c in enumerate(cls):
        x0 = gi * 172 + 6
        for ti, (T, col) in enumerate(Ts):
            p = sm(T)[gi]; h = p * 170
            sv += srect(x0 + ti * 50, 214 - h, 44, h, col, "none", 4) + stext(x0 + ti * 50 + 22, 214 - h - 6, f"{p:.2f}", 16, col, 800, "middle")
        sv += stext(x0 + 70, 240, c.replace("_", " "), 18, "#0f172a", 700, "middle")
    for i, (T, col) in enumerate(Ts):
        sv += srect(300 + 0 * i, 8 + 0, 0, 0, "none") 
    sv += "</svg>"
    leg = "".join(f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:14px"><span style="width:18px;height:18px;border-radius:4px;background:{c};display:inline-block"></span><b>T = {T}</b></span>' for T, c in Ts)
    pa = card(t("① Nhiệt độ làm xác suất “sắc” hơn hay “mềm” hơn", "① Temperature makes probabilities sharper or softer"),
              f'<div class="row" style="gap:18px;align-items:center"><div>{sv}<div style="margin-top:4px">{leg}</div></div><div style="flex:1;font-size:19.5px">'
              + eq("P(c) = exp(s<sub>c</sub> / T) / Σ<sub>k</sub> exp(s<sub>k</sub> / T)", "blue") +
              f'<p>{t("Logit ví dụ: [3.2, 1.1, 0.4]. <b>T &gt; 1</b> làm mềm (kém tự tin), <b>T &lt; 1</b> làm sắc (tự tin hơn). <b>T không đổi nhãn dự đoán</b>, chỉ đổi mức tự tin.", "Example logits: [3.2, 1.1, 0.4]. <b>T &gt; 1</b> softens (less confident), <b>T &lt; 1</b> sharpens (more confident). <b>T never changes the predicted label</b>, only the confidence.")}</p></div></div>', "blue")
    # NLL toy curve
    rng = np.random.default_rng(5)
    L = rng.normal(0, 1, (60, 3)) + np.array([2.4, 0, 0]); y = np.zeros(60, int)
    flip = rng.choice(60, 6, replace=False); y[flip] = rng.integers(1, 3, 6)
    Tg = np.geomspace(0.25, 4.0, 61)
    def nll(T):
        z = L / T; z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        return -np.mean(np.log(p[np.arange(60), y] + 1e-12))
    ys = np.array([nll(T) for T in Tg]); tb = Tg[ys.argmin()]
    W, H = 480, 230
    cs = svg_open(W, H + 40)
    lo, hi = ys.min(), min(ys.max(), ys.min() + 1.6)
    pts = []
    for T, v in zip(Tg, ys):
        x = 40 + (math.log(T) - math.log(0.25)) / (math.log(4) - math.log(0.25)) * (W - 60); yy = H - (min(v, hi) - lo) / (hi - lo) * (H - 30) - 6
        pts.append(f"{x:.1f},{yy:.1f}")
    xb = 40 + (math.log(tb) - math.log(0.25)) / (math.log(4) - math.log(0.25)) * (W - 60)
    cs += f'<polyline points="{" ".join(pts)}" fill="none" stroke="#2563eb" stroke-width="4"/>' + sline(xb, 10, xb, H, "#15803d", 3, "7 4") + stext(xb + 8, 26, f"T* = {tb:.2f}", 19, "#15803d", 800)
    cs += stext(40, H + 28, t("T nhỏ (sắc)", "small T (sharp)"), 16, "#475569", 600) + stext(W - 20, H + 28, t("T lớn (mềm)", "large T (soft)"), 16, "#475569", 600, "end") + stext(0, 14, "NLL", 17, "#475569", 700) + "</svg>"
    pb = card(t("② Chọn T* bằng cách cực tiểu NLL trên Validation", "② Pick T* by minimising NLL on Validation"),
              f'<div class="row" style="gap:16px;align-items:center">{cs}<div style="flex:1;font-size:19.5px">{t("NLL = trung bình của −log(xác suất gán cho lớp <b>đúng</b>). Code thử 61 giá trị T từ 0.25 đến 4 và chọn T tốt nhất.", "NLL = average of −log(probability given to the <b>true</b> class). The code tries 61 values of T from 0.25 to 4 and keeps the best.")}<p class="small muted">{t("Đường cong là dữ liệu giả lập (60 mẫu). Giá trị thật của dự án: <b>T* = 0.758</b>.", "The curve uses toy data (60 samples). The project’s real value is <b>T* = 0.758</b>.")}</p></div></div>', "green")
    # ECE toy
    bins = [(0.5, 0.6, 10, .55, .50), (0.6, 0.7, 20, .65, .60), (0.7, 0.8, 30, .75, .80), (0.8, 0.9, 50, .85, .88), (0.9, 1.0, 90, .96, .97)]
    N = sum(b[2] for b in bins); ece = sum(b[2] / N * abs(b[4] - b[3]) for b in bins)
    rs = svg_open(300, 300)
    rs += srect(30, 10, 260, 260, "#fff", "#cbd5e1", 4) + sline(30, 270, 290, 10, "#94a3b8", 3, "6 4")
    for lo_, hi_, n, conf, acc in bins:
        x = 30 + (lo_ - 0.5) / 0.5 * 260; w = 0.1 / 0.5 * 260
        rs += srect(x + 4, 270 - (acc - 0.5) / 0.5 * 260, w - 8, (acc - 0.5) / 0.5 * 260, "#60a5fa", "#1d4ed8", 3, 2)
    rs += stext(160, 296, t("confidence (xác suất tối đa)", "confidence (max probability)"), 16, "#475569", 700, "middle") + stext(0, 22, "acc", 16, "#475569", 700)
    rs += "</svg>"
    rows = "".join(f'<tr><td>{lo_:.1f}–{hi_:.1f}</td><td>{n}</td><td>{conf:.2f}</td><td>{acc:.2f}</td><td>{abs(acc-conf):.2f}</td></tr>' for lo_, hi_, n, conf, acc in bins)
    pc = card(t("③ ECE: confidence có khớp với độ đúng thật không?", "③ ECE: does confidence match real accuracy?"),
              f'<div class="col" style="gap:10px;align-items:center">{rs}<div style="width:100%"><table class="tbl" style="font-size:17px"><tr><th>bin</th><th>n</th><th>conf</th><th>acc</th><th>|gap|</th></tr>{rows}</table>'
              + eq(f"ECE = Σ (n<sub>b</sub>/N)·|acc<sub>b</sub> − conf<sub>b</sub>| = {ece:.3f}", "violet") + f'<p class="small muted">{t("Ví dụ giả lập, N = 200. Thanh xanh = độ đúng thực; đường chéo = hiệu chỉnh hoàn hảo.", "Toy example, N = 200. Blue bars = actual accuracy; the diagonal = perfect calibration.")}</p></div></div>', "violet")
    e1 = float(t4.iloc[0, 7]); e2 = float(t4[t4.iloc[:, 1].round(2) == 0.65].iloc[0, 7]); e3 = float(t4[t4.iloc[:, 1].round(2) == 1.0].iloc[0, 7])
    mx = max(e1, e2, e3)
    ds = svg_open(440, 3 * 56 + 6)
    for i, (n, v, col) in enumerate([(t("Chỉ Stage 1", "Stage 1 only"), e1, "#15803d"), ("τ = 0.65", e2, "#2563eb"), (t("Luôn Stage 2", "Always Stage 2"), e3, "#dc2626")]):
        y = i * 56 + 4
        ds += stext(0, y + 22, n, 18, "#0f172a", 700) + srect(150, y, 180 * v / mx, 30, col, "none", 5) + stext(150 + 180 * v / mx + 8, y + 23, f"{v:.4f}", 19, col, 800)
    ds += "</svg>"
    pd_ = card(t("④ ECE thật (Table 4) — càng thấp càng tốt", "④ Real ECE (Table 4) — lower is better"), ds +
               f'<p class="small muted">{t("Stage 1 đã hiệu chỉnh tốt nhất; ensemble Stage 2 chưa hiệu chỉnh nên ECE lớn hơn nhiều.", "Stage 1 is the best calibrated; the uncalibrated Stage-2 ensemble has a much larger ECE.")}</p>', "amber")
    foot = t("Code: <span class='mono'>models.CalibratedConfidenceGatedSystem.fit_and_calibrate</span> (np.geomspace(0.25, 4.0, 61)), <span class='mono'>compute_ece_and_aurc</span> (10 bin). Biểu đồ ④: Table 4 (", "Code: <span class='mono'>models.CalibratedConfidenceGatedSystem.fit_and_calibrate</span> (np.geomspace(0.25, 4.0, 61)), <span class='mono'>compute_ece_and_aurc</span> (10 bins). Chart ④: Table 4 (") + SNAPSHOT["name"] + t("). Các panel ①–③ là ví dụ giả lập để dạy.", "). Panels ①–③ are toy examples for teaching.")
    return page(lang, t("Hình F13 · Hiệu chỉnh xác suất", "Figure F13 · Probability calibration"),
        t("Temperature scaling và ECE: làm cho “độ tự tin” đáng tin hơn", "Temperature scaling and ECE: making “confidence” more trustworthy"),
        t("Cổng tin cậy chỉ có ý nghĩa nếu xác suất tối đa phản ánh đúng khả năng đúng.", "The confidence gate only makes sense if the max probability reflects the real chance of being right."),
        pa + '<div style="height:16px"></div>' + pb + '<div style="height:16px"></div>' + f'<div class="grid2">{pc}{pd_}</div>', foot)
FIGS.append(("F13", "temperature_scaling_ece", f13, True))

# =============================================================== F14 gate worked example
def f14(lang):
    t = t_factory(lang)
    t4 = table(4)
    cls8 = ["Anthr.", "Bact.", "Weevil", "DieBack", "Midge", "Healthy", "Powdery", "Sooty"]
    def bars(p, hi):
        s = svg_open(300, 8 * 21 + 4)
        for i, (c, v) in enumerate(zip(cls8, p)):
            y = i * 21 + 2
            s += stext(0, y + 15, c, 14, "#475569", 600) + srect(62, y + 2, 188, 15, "#e2e8f0", "none", 3) + srect(62, y + 2, 188 * v, 15, "#0f766e" if i == hi else "#94a3b8", "none", 3) + stext(256, y + 15, f"{v:.2f}", 15, "#0f172a", 700)
        return s + "</svg>"
    A = [.03, .02, .02, .03, .04, .82, .03, .01]; B = [.30, .02, .02, .03, .03, .04, .54, .02]; C = [.17, .08, .06, .43, .10, .05, .07, .04]
    def ex(name, p, tone):
        conf = max(p); fast = conf >= 0.65; hi = int(np.argmax(p))
        verdict = (f'<span class="ok">{conf:.2f} ≥ 0.65 → {t("ĐƯỜNG NHANH", "FAST PATH")}</span>' if fast else f'<span class="no">{conf:.2f} &lt; 0.65 → {t("CHUYỂN STAGE 2", "ESCALATE TO STAGE 2")}</span>')
        return card(name, f'<div style="display:flex;justify-content:center">{bars(p, hi)}</div><div style="margin-top:8px;font-size:20px;font-weight:800;text-align:center">{verdict}</div>', tone, h="h4")
    top = f'<div class="grid3" style="gap:14px">{ex(t("Ảnh A: lá khỏe, rõ", "Image A: clear, healthy leaf"), A, "green")}{ex(t("Ảnh B: lưỡng lự", "Image B: borderline"), B, "red")}{ex(t("Ảnh C: mơ hồ", "Image C: ambiguous"), C, "red")}</div>'
    # stage-2 toy for B (3 classes shown)
    cn = ["Powdery", "Anthr.", t("6 lớp còn lại", "other 6 classes")]
    P1 = np.array([.54, .30, .16]); SV = np.array([.40, .50, .10]); ML = np.array([.35, .55, .10]); KN = np.array([.57, .29, .14])
    P2 = .55 * SV + .30 * ML + .15 * KN; PF = .30 * P1 + .70 * P2; PF = PF / PF.sum()
    def r3(v): return "".join(f'<td class="mono" style="text-align:center;{"font-weight:800;color:#b91c1c" if i==int(np.argmax(v)) else ""}">{x:.2f}</td>' for i, x in enumerate(v))
    tb = (f'<table class="tbl"><tr><th>{t("Ảnh B — chỉ 3 lớp hàng đầu", "Image B — top 3 classes only")}</th>' + "".join(f'<th style="text-align:center">{c}</th>' for c in cn) + '</tr>'
          f'<tr><td>P₁ ({t("Stage 1", "Stage 1")})</td>{r3(P1)}</tr><tr><td>SVM × 0.55</td>{r3(SV)}</tr><tr><td>MLP × 0.30</td>{r3(ML)}</tr><tr><td>kNN × 0.15</td>{r3(KN)}</tr>'
          f'<tr><td><b>P₂ = 0.55·SVM + 0.30·MLP + 0.15·kNN</b></td>{r3(P2)}</tr><tr><td><b>P<sub>final</sub> = 0.30·P₁ + 0.70·P₂</b></td>{r3(PF)}</tr></table>')
    mid = card(t("Stage 2 xử lý ảnh B (số liệu giả lập để dạy)", "How Stage 2 handles image B (toy numbers for teaching)"), tb +
               f'<p class="small muted" style="margin-top:8px">{t("Số đỏ = lớp thắng. Ở đây Stage 1 nghiêng về Powdery, nhưng ensemble kéo về Anthracnose. Stage 1 vẫn góp 30% vào kết quả cuối.", "Red = winning class. Here Stage 1 leans Powdery but the ensemble pulls toward Anthracnose. Stage 1 still contributes 30% to the final answer.")}</p>', "violet")
    # tau sweep chart
    rows = t4.iloc[0:9]
    xs = [float(x) for x in rows.iloc[:, 3]]; ys = [float(x) for x in rows.iloc[:, 4]]; taus = [float(x) for x in rows.iloc[:, 1]]
    full = float(t4.iloc[9, 4])
    W, H = 640, 300; x0, y0 = 70, 20
    xmax, ymin, ymax = 8.0, 97.6, 99.0
    cs = svg_open(W, H + 84)
    for gv in [97.8, 98.0, 98.2, 98.4, 98.6, 98.8]:
        yy = y0 + (ymax - gv) / (ymax - ymin) * H
        cs += sline(x0, yy, W - 10, yy, "#e2e8f0", 1.5) + stext(x0 - 8, yy + 6, f"{gv:.1f}", 16, "#64748b", 600, "end")
    cs += sline(x0, y0 + H, W - 10, y0 + H, "#64748b", 2)
    px = lambda v: x0 + v / xmax * (W - x0 - 20); py = lambda v: y0 + (ymax - v) / (ymax - ymin) * H
    cs += f'<polyline points="{" ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys))}" fill="none" stroke="#2563eb" stroke-width="4"/>'
    for x, y_, tau in zip(xs, ys, taus):
        sel = abs(tau - 0.65) < 1e-6
        cs += f'<circle cx="{px(x):.1f}" cy="{py(y_):.1f}" r="{9 if sel else 6}" fill="{"#dc2626" if sel else "#2563eb"}" stroke="#fff" stroke-width="2"/>'
        if tau in (0.0, 0.65, 0.85): cs += (stext(px(x) - 12, py(y_) - 16, "τ=0.65", 16, "#dc2626", 800, "end") if sel else stext(px(x) + 6, py(y_) + (26 if tau == 0.0 else -14), "τ=" + (f"{tau:.2f}" if tau > 0 else "0 (Stage 1)"), 16, "#1e3a8a", 800))
    for v in range(0, 9, 2): cs += stext(px(v), y0 + H + 24, f"{v}%", 16, "#64748b", 600, "middle")
    cs += stext((x0 + W) / 2, y0 + H + 50, t("Tỷ lệ ảnh test bị chuyển sang Stage 2", "Share of test images routed to Stage 2"), 17, "#0f172a", 700, "middle") + stext(0, 14, t("Accuracy (%)", "Accuracy (%)"), 16, "#475569", 700)
    cs += "</svg>"
    sel_row = t4[t4.iloc[:, 1].round(2) == 0.65].iloc[0]
    sw = card(t("Đánh đổi ngưỡng τ (Table 4)", "The τ trade-off (Table 4)"),
              f'<div class="row" style="gap:16px;align-items:center">{cs}<div style="flex:1;font-size:19px">'
              f'<p style="margin:0 0 8px">τ = <b>0.65</b> {t("được chọn trên <b>Validation</b>:", "was chosen on <b>Validation</b>:")} {float(sel_row.iloc[3]):.2f}% {t("chuyển Stage 2", "routed")}, <b>{float(sel_row.iloc[4]):.2f}%</b> acc.</p>'
              f'<p style="margin:0 0 8px">{t("Luôn chạy Stage 2:", "Always running Stage 2:")} <b>{full:.2f}%</b> {t("với 100% chuyển.", "with 100% routed.")}</p>'
              f'{note(t("CI 95% của các điểm chồng lấn rất nhiều — hiệu ứng của cổng là <b>nhỏ</b>, không nên nói quá.", "The 95% CIs of these points overlap heavily — the gate’s effect is <b>small</b>; do not over-claim."), "warn")}</div></div>', "blue")
    foot = t("Code: <span class='mono'>models.CalibratedConfidenceGatedSystem._predict_from_scaled</span> (SVM 0.55 / MLP 0.30 / kNN 0.15; 0.30·P₁ + 0.70·P₂). Biểu đồ: Table 4 (", "Code: <span class='mono'>models.CalibratedConfidenceGatedSystem._predict_from_scaled</span> (SVM 0.55 / MLP 0.30 / kNN 0.15; 0.30·P₁ + 0.70·P₂). Chart: Table 4 (") + SNAPSHOT["name"] + t("). Xác suất của ảnh A/B/C và bảng Stage 2 là ví dụ giả lập.", "). Probabilities for images A/B/C and the Stage-2 table are toy examples.")
    return page(lang, t("Hình F14 · Phân loại hai tầng", "Figure F14 · Two-stage classification"),
        t("Cổng tin cậy hoạt động thế nào — ví dụ cụ thể", "How the confidence gate works — a concrete walk-through"),
        t("Ngưỡng τ = 0.65 quyết định ảnh nào đi đường nhanh, ảnh nào cần Stage 2.", "The threshold τ = 0.65 decides which images take the fast path and which need Stage 2."),
        top + '<div style="height:16px"></div>' + mid + '<div style="height:16px"></div>' + sw, foot)
FIGS.append(("F14", "confidence_gate_walkthrough", f14, True))

# =============================================================== F15 metrics primer
def f15(lang):
    t = t_factory(lang)
    cm = np.array([[48, 2, 0], [5, 40, 5], [0, 1, 19]]); names = ["A", "B", "C"]
    tp = np.diag(cm); prec = tp / cm.sum(0); rec = tp / cm.sum(1); f1 = 2 * prec * rec / (prec + rec); acc = tp.sum() / cm.sum()
    def cmsvg():
        cs = 66; sv = svg_open(3 * cs + 74, 3 * cs + 64)
        sv += stext(74 + 3 * cs / 2, 18, t("Dự đoán", "Predicted"), 17, "#475569", 700, "middle")
        for i in range(3):
            sv += stext(74 + i * cs + cs / 2, 38, names[i], 18, "#0f172a", 800, "middle") + stext(60, 52 + i * cs + cs / 2 + 7, names[i], 18, "#0f172a", 800, "end")
            for j in range(3):
                v = cm[i, j]; ok = i == j
                sv += srect(74 + j * cs, 46 + i * cs, cs - 3, cs - 3, "#bbf7d0" if ok else ("#fecaca" if v > 0 else "#f1f5f9"), "#64748b", 6, 2) + stext(74 + j * cs + cs / 2, 46 + i * cs + cs / 2 + 8, str(v), 24, "#0f172a", 800, "middle")
        sv += stext(0, 46 + 3 * cs / 2, t("Thật", "True"), 17, "#475569", 700)
        return sv + "</svg>"
    rows = "".join(f'<tr><td><b>{n}</b></td><td>{p:.3f}</td><td>{r:.3f}</td><td>{f:.3f}</td></tr>' for n, p, r, f in zip(names, prec, rec, f1))
    pa = card(t("① Accuracy, Precision, Recall, F1, Macro-F1", "① Accuracy, Precision, Recall, F1, Macro-F1"),
              f'<div class="row" style="gap:16px;align-items:center">{cmsvg()}<div style="flex:1"><table class="tbl" style="font-size:17px"><tr><th>{t("Lớp", "Class")}</th><th>Precision</th><th>Recall</th><th>F1</th></tr>{rows}</table>'
              f'<div style="margin-top:8px;font-size:19px">Accuracy = {tp.sum()}/{cm.sum()} = <b>{acc:.3f}</b><br>Macro-F1 = ({" + ".join(f"{x:.3f}" for x in f1)})/3 = <b>{f1.mean():.3f}</b></div></div></div>'
              + eq("Precision = TP/(TP+FP) &nbsp;·&nbsp; Recall = TP/(TP+FN) &nbsp;·&nbsp; F1 = 2PR/(P+R)", "blue") +
              f'<p class="small muted">{t("Macro-F1 coi mọi lớp ngang nhau; lớp nhỏ làm tụt Macro-F1 mạnh hơn Accuracy (ở đây lớp C chỉ có 20 ảnh).", "Macro-F1 treats every class equally; a small class pulls Macro-F1 down more than Accuracy (class C has only 20 images here).")}</p>', "blue")
    # bootstrap
    rng = np.random.default_rng(11); N = 717; p = 0.9847
    base = np.array([1] * 706 + [0] * (N - 706))
    boots = np.array([base[rng.integers(0, N, N)].mean() for _ in range(1000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    bins = np.linspace(boots.min(), boots.max(), 26); h, _ = np.histogram(boots, bins)
    W, H = 470, 170
    sv = svg_open(W, H + 54)
    for i, v in enumerate(h):
        bh = v / h.max() * H; x = 10 + i * (W - 20) / 25
        inside = bins[i] >= lo - 1e-9 and bins[i + 1] <= hi + 1e-9
        sv += srect(x, H - bh, (W - 20) / 25 - 2, bh, "#60a5fa" if inside else "#fca5a5", "none", 2)
    xl = 10 + (lo - bins[0]) / (bins[-1] - bins[0]) * (W - 20); xh = 10 + (hi - bins[0]) / (bins[-1] - bins[0]) * (W - 20)
    sv += sline(xl, 0, xl, H, "#1d4ed8", 3, "6 4") + sline(xh, 0, xh, H, "#1d4ed8", 3, "6 4") + stext((xl + xh) / 2, H + 26, f"95% CI ≈ [{lo:.3f}, {hi:.3f}]", 19, "#1d4ed8", 800, "middle") + "</svg>"
    pb = card(t("② Bootstrap: “nếu test khác đi một chút thì sao?”", "② Bootstrap: “what if the test set were slightly different?”"),
              f'<div style="font-size:19px">{t("Lấy mẫu <b>có hoàn lại</b> N ảnh test, tính lại chỉ số, lặp 1,000 lần; khoảng giữa 95% = CI.", "Resample the N test images <b>with replacement</b>, recompute the metric, repeat 1,000 times; the middle 95% = the CI.")}</div>{sv}'
              f'<p class="small muted">{t("Mô phỏng giả lập: N = 717, 706 ảnh đúng (98.47%). Repo dùng bootstrap cho <b>Macro-F1</b>.", "Toy simulation: N = 717, 706 correct (98.47%). The repo bootstraps <b>Macro-F1</b>.")}</p>', "teal")
    b, c = 12, 3
    pv = binomtest(b, b + c, 0.5).pvalue
    pc = card(t("③ McNemar: hai mô hình khác nhau thật không?", "③ McNemar: are two models really different?"),
              f'<table class="tbl" style="font-size:18px"><tr><th></th><th>{t("B đúng", "B right")}</th><th>{t("B sai", "B wrong")}</th></tr>'
              f'<tr><td><b>{t("A đúng", "A right")}</b></td><td>640</td><td class="hl" style="background:#fef08a"><b>{b}</b></td></tr><tr><td><b>{t("A sai", "A wrong")}</b></td><td class="hl" style="background:#fef08a"><b>{c}</b></td><td>62</td></tr></table>'
              f'<p style="font-size:19px;margin:8px 0">{t("Chỉ hai ô <b>bất đồng</b> (vàng) có thông tin: nếu hai mô hình ngang nhau, mỗi bên thắng ~50%.", "Only the two <b>disagreement</b> cells (yellow) carry information: if the models were equal, each would win ~50% of them.")}</p>'
              + eq(f"{t('p chính xác (nhị thức, hai phía)', 'exact two-sided binomial p')} = {pv:.3f}", "violet") +
              f'<p class="small muted">{t("Ví dụ giả lập. Repo so mỗi cấu hình với M4 (<span class=\"mono\">evaluation.mcnemar_exact_pvalue</span>).", "Toy example. The repo compares each configuration against M4 (<span class=\"mono\">evaluation.mcnemar_exact_pvalue</span>).")}</p>', "violet")
    # AURC toy
    flags = [1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0]   # sorted by confidence desc; 1=correct
    cum = [(i + 1 - sum(flags[:i + 1])) / (i + 1) for i in range(len(flags))]
    aurc = float(np.mean(cum))
    W, H = 470, 170
    ss = svg_open(W, H + 54)
    ss += sline(30, H, W - 6, H, "#64748b", 2) + sline(30, 6, 30, H, "#64748b", 2)
    pts = " ".join(f"{30 + (i + 1) / len(flags) * (W - 40):.1f},{H - cum[i] / 0.45 * (H - 14):.1f}" for i in range(len(flags)))
    ss += f'<polyline points="{pts}" fill="none" stroke="#b45309" stroke-width="4"/>'
    for i in range(len(flags)):
        ss += f'<circle cx="{30 + (i + 1) / len(flags) * (W - 40):.1f}" cy="{H - cum[i] / 0.45 * (H - 14):.1f}" r="5.5" fill="{"#15803d" if flags[i] else "#dc2626"}"/>'
    ss += stext(30, H + 24, t("ít ảnh (chỉ ảnh rất tự tin)", "few images (most confident only)"), 16, "#475569", 600) + stext(W - 6, H + 24, t("tất cả ảnh", "all images"), 16, "#475569", 600, "end") + stext(30, H + 46, t("Độ phủ (coverage) →", "Coverage →"), 16, "#0f172a", 700) + stext(0, 14, "risk", 16, "#475569", 700)
    ss += "</svg>"
    pd_ = card(t("④ AURC: sai bao nhiêu nếu chỉ trả lời khi tự tin?", "④ AURC: how wrong are we if we only answer when confident?"),
               f'<div class="row" style="gap:24px;align-items:center"><div style="flex:1;font-size:19.5px">{t("Sắp ảnh theo confidence giảm dần; với mỗi độ phủ k tính <b>tỷ lệ sai trong k ảnh tự tin nhất</b>. AURC = trung bình các giá trị đó (<b>càng thấp càng tốt</b>).", "Sort images by decreasing confidence; for each coverage k compute the <b>error rate among the k most confident</b>. AURC = the average of those values (<b>lower is better</b>).")}'
               f'<p class="small muted">{t("Ví dụ 12 ảnh: xanh = đúng, đỏ = sai. AURC giả lập", "12-image toy: green = right, red = wrong. Toy AURC")} = <b>{aurc:.3f}</b>.</p></div><div>{ss}</div></div>', "amber")
    foot = t("Code: <span class='mono'>evaluation.bootstrap_macro_f1_ci</span> (percentile 2.5/97.5, 1,000–1,500 lần), <span class='mono'>mcnemar_exact_pvalue</span>, <span class='mono'>models.compute_ece_and_aurc</span>. Mọi số trong hình này là ví dụ giả lập để dạy, không phải kết quả của dự án.", "Code: <span class='mono'>evaluation.bootstrap_macro_f1_ci</span> (percentile 2.5/97.5, 1,000–1,500 resamples), <span class='mono'>mcnemar_exact_pvalue</span>, <span class='mono'>models.compute_ece_and_aurc</span>. Every number in this figure is a teaching toy, not a project result.")
    return page(lang, t("Hình F15 · Đo lường", "Figure F15 · Measurement"),
        t("Các chỉ số và kiểm định dùng trong báo cáo", "The metrics and tests used in the report"),
        t("Accuracy, Macro-F1, khoảng tin cậy bootstrap, McNemar và AURC — mỗi thứ một ví dụ nhỏ.", "Accuracy, Macro-F1, bootstrap CI, McNemar and AURC — one small example each."),
        pa + '<div style="height:16px"></div>' + f'<div class="grid2">{pb}{pc}</div><div style="height:16px"></div>{pd_}', foot)
FIGS.append(("F15", "metrics_and_tests_primer", f15, False))
