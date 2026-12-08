"""Batch B - preprocessing (ROI, quality gates) and handcrafted features."""
from lib import *
import numpy as np, cv2, math
FIGS = []

def overlay(name, size, shapes, px=False, vb=128):
    """image + SVG overlay in a square box of `size` css px; shapes drawn in a vb x vb coordinate system."""
    return (f'<div style="position:relative;width:{size}px;height:{size}px;flex:none"><img class="im{" px" if px else ""}" src="assets/{name}.png" style="width:{size}px;height:{size}px">'
            f'<svg style="position:absolute;left:0;top:0" width="{size}" height="{size}" viewBox="0 0 {vb} {vb}">{shapes}</svg></div>')

# =============================================================== F06 segmentation
def f06(lang):
    t = t_factory(lang)
    hist = np.array(META["seg"]["hist"], float); otsu = META["seg"]["otsu"]
    # histogram svg (log scale)
    W, H = 520, 190
    s = svg_open(W, H + 34)
    mx = np.log1p(hist.max())
    for i, v in enumerate(hist):
        h = (np.log1p(v) / mx) * H
        s += f'<rect x="{12 + i * 1.95:.1f}" y="{H - h:.1f}" width="1.9" height="{h:.1f}" fill="{"#94a3b8" if i <= otsu else "#16a34a"}"/>'
    xo = 12 + otsu * 1.95
    s += sline(xo, 6, xo, H, "#dc2626", 4, "8 5") + stext(xo + 8, 26, f"Otsu t = {otsu:.0f}", 19, "#b91c1c", 800)
    s += stext(14 + 20, H + 26, t("nền (điểm thấp)", "background (low score)"), 17, "#475569", 700) + stext(W - 8, H + 26, t("lá (điểm cao)", "leaf (high score)"), 17, "#15803d", 700, "end")
    s += "</svg>"
    maps = "".join(f'<div class="imc">{im(n, 190, 190)}<div class="cap"><b>{c}</b></div></div>' for n, c in [
        ("seg_S", t("S: độ bão hòa (HSV)", "S: saturation (HSV)")), ("seg_C", t("Chroma = √(a²+b²) (LAB)", "Chroma = √(a²+b²) (LAB)")), ("seg_score", t("Điểm S_score", "Salience score"))])
    r1 = card(t("Bước 1 — Tạo “bản đồ nổi bật”", "Step 1 — Build a “salience map”"),
        f'<div class="row" style="align-items:center;gap:14px">{imc("seg_S", t("S: độ bão hòa (HSV)", "S: saturation (HSV)"), 168, 168)}<div style="font-size:34px;font-weight:800;color:#0f766e">×0.60</div>'
        f'<div style="font-size:30px;font-weight:800">+</div>{imc("seg_C", "Chroma = √(a²+b²) (LAB)", 168, 168)}<div style="font-size:34px;font-weight:800;color:#0f766e">×1.25</div>'
        f'<div style="font-size:30px;font-weight:800">=</div>{imc("seg_score", t("Điểm nổi bật (0–255)", "Salience score (0–255)"), 168, 168)}</div>'
        + eq(t("score = clip(0.60·S + 1.25·Chroma, 0, 255)  —  lá có màu “rực” hơn nền trắng/xám", "score = clip(0.60·S + 1.25·Chroma, 0, 255)  —  the leaf is more colourful than the white/grey background"), "teal"), "teal")
    r2 = card(t("Bước 2 — Otsu: tự chọn ngưỡng tách nền / lá", "Step 2 — Otsu: pick the background/leaf threshold automatically"),
        f'<div class="row" style="gap:20px;align-items:center"><div>{s}</div><div style="flex:1;font-size:19.5px">'
        f'{t("Otsu thử mọi ngưỡng 0…255 và chọn ngưỡng làm <b>hai nhóm điểm tách nhau nhất</b> (phương sai giữa hai lớp lớn nhất). Không cần đặt tay.", "Otsu tries every threshold 0…255 and keeps the one that separates the pixels into <b>the two most distinct groups</b> (largest between-class variance). No hand tuning.")}'
        f'<p class="small muted">{t("Trục dọc: log. Xám = dưới ngưỡng, xanh = trên ngưỡng.", "Vertical axis: log. Grey = below threshold, green = above.")}</p></div></div>', "blue")
    # morphology toy
    g = np.zeros((9, 9), np.uint8); g[2:7, 1:8] = 1; g[4, 4] = 0; g[0, 8] = 1       # hole + speck
    k = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(g, cv2.MORPH_CLOSE, k); opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k)
    def grid(a, cs=22):
        sv = svg_open(9 * cs + 2, 9 * cs + 2)
        for y in range(9):
            for x in range(9):
                sv += f'<rect x="{x*cs+1}" y="{y*cs+1}" width="{cs}" height="{cs}" fill="{"#0f766e" if a[y,x] else "#fff"}" stroke="#94a3b8" stroke-width="1"/>'
        return sv + "</svg>"
    toy = (f'<div class="row" style="gap:14px;align-items:center;justify-content:center"><div class="imc">{grid(g)}<div class="cap">{t("Mask thô: có lỗ + nhiễu", "Raw mask: hole + speck")}</div></div>{arrow("right","slate",34,"close")}'
           f'<div class="imc">{grid(closed)}<div class="cap">{t("Lỗ được lấp", "Hole filled")}</div></div>{arrow("right","slate",34,"open")}<div class="imc">{grid(opened)}<div class="cap">{t("Đốm nhiễu bị xóa", "Speck removed")}</div></div></div>')
    chain = "".join(x for x in [
        imc("seg_otsu", t("① Sau Otsu", "① After Otsu"), 150, 150), arrow("right", "slate", 30),
        imc("seg_m1", t("② Bỏ nền studio (V&gt;230,S&lt;28) + viền 3%", "② Drop studio bg (V&gt;230,S&lt;28) + 3% border"), 150, 150), arrow("right", "slate", 30),
        imc("seg_m2", t("③ Closing 7×7 ×2", "③ Closing 7×7 ×2"), 150, 150), arrow("right", "slate", 30),
        imc("seg_m3", t("④ Opening 7×7", "④ Opening 7×7"), 150, 150)])
    r3 = card(t("Bước 3 — Làm sạch mask bằng phép hình thái", "Step 3 — Clean the mask with morphology"),
        f'<div class="row" style="align-items:flex-start;gap:6px;justify-content:space-between">{chain}</div>'
        f'<div style="height:10px"></div>{toy}<p class="small muted" style="text-align:center">{t("Minh họa lưới 9×9 với kernel 3×3 (code thật dùng kernel elip 7×7).", "Illustration on a 9×9 grid with a 3×3 kernel (the real code uses a 7×7 elliptical kernel).")}</p>', "violet")
    r4 = card(t("Bước 4 — Chọn thành phần liên thông lớn nhất", "Step 4 — Keep the largest connected component"),
        f'<div class="row" style="gap:20px;align-items:center"><div class="imc">{im("seg_overlay",190,190)}<div class="cap">{t("Viền mask trên ảnh", "Mask contour on the image")}</div></div>'
        f'<div class="imc">{im("seg_fg",190,190)}<div class="cap">foreground_rgb</div></div>'
        f'<div style="flex:1;font-size:19.5px">{t("Giữ vùng lớn nhất nếu diện tích nằm trong <b>4% – 92%</b> ảnh; nếu không, dùng <b>elip dự phòng</b> ở giữa. Trả về <span class=\"mono\">foreground_rgb</span>, <span class=\"mono\">background_rgb</span>, <span class=\"mono\">mask</span>.", "Keep the largest region if its area is within <b>4% – 92%</b> of the image; otherwise fall back to a <b>centred ellipse</b>. Returns <span class=\"mono\">foreground_rgb</span>, <span class=\"mono\">background_rgb</span>, <span class=\"mono\">mask</span>.")}'
        f'<p class="small muted">{t("Ở ví dụ này lá chiếm", "In this example the leaf covers")} <b>{META["seg"]["area_frac"]*100:.1f}%</b> {t("diện tích ảnh.", "of the image.")}</p></div></div>', "green")
    nt = note(t("<b>Đây là phân đoạn bằng luật (heuristic)</b>, không phải mạng học sâu. Nó có thể sai khi nền nhiều màu hoặc lá có vùng xám/trắng (bệnh phấn trắng).", "<b>This is rule-based (heuristic) segmentation</b>, not a deep network. It can fail on colourful backgrounds or on leaves with grey/white areas (e.g. powdery mildew)."), "warn")
    foot = t("Code: <span class='mono'>preprocessing.segment_plant_organ_roi</span>. ", "Code: <span class='mono'>preprocessing.segment_plant_organ_roi</span>. ") + syn(lang)
    return page(lang, t("Hình F06 · Tiền xử lý (1/2)", "Figure F06 · Preprocessing (1/2)"),
        t("Tách chiếc lá khỏi nền — từng bước", "Separating the leaf from the background — step by step"),
        t("Điểm nổi bật → ngưỡng Otsu → làm sạch → chọn vùng lớn nhất.", "Salience score → Otsu threshold → cleaning → largest region."),
        r1 + '<div style="height:16px"></div>' + r2 + '<div style="height:16px"></div>' + r3 + '<div style="height:16px"></div>' + r4 + '<div style="height:14px"></div>' + nt, foot)
FIGS.append(("F06", "roi_segmentation_steps", f06, False))

# =============================================================== F07 quality gates
def f07(lang):
    t = t_factory(lang)
    N = META["noise"]; G = META["glare"]; C = META["contrast"]
    t5 = table(5)
    # --- noise lane
    def ncol(sg):
        est = N[str(sg)]["est"]; act = N[str(sg)]["act"]
        tone = {"none": "green", "gauss": "amber", "median+gauss": "red"}[act]
        lab = {"none": t("Giữ nguyên", "Leave as is"), "gauss": t("Gaussian nhẹ", "Light Gaussian"), "median+gauss": t("Median + Gaussian", "Median + Gaussian")}[act]
        return (f'<div class="imc" style="gap:4px">{im("noise_in_"+str(sg),150,150)}<div style="font-weight:800;font-size:19px">σ {t("thêm", "added")} = {sg}</div>'
                f'<div class="mono" style="font-size:19px">σ̂ = {est:.1f}</div><div class="tone-{tone}"><span class="pill solid">{lab}</span></div></div>')
    resid = [-2, 0, 1, -1, 0, 3, 0, -1, 2]
    absd = sorted(abs(r) for r in resid)
    noise = card(t("Cổng 1 · Nhiễu hạt (MAD)", "Gate 1 · Sensor grain (MAD)"),
        f'<div class="row" style="gap:18px;align-items:flex-start"><div style="flex:1.05"><div class="grid4" style="gap:10px">{"".join(ncol(s) for s in [0,5,10,20])}</div>'
        f'<p class="small muted" style="margin-top:8px">{t("σ̂ do code đo trên ảnh minh họa; với nhiễu trắng, σ̂ ≈ 0.59×σ thêm vào (đo trên phần dư của median 3×3). <b>Ngưỡng 5.5 và 10 áp dụng cho σ̂</b>.", "σ̂ measured by the real code on the illustrative leaf; for white noise σ̂ ≈ 0.59×injected σ (it is computed on the 3×3 median residual). <b>The 5.5 and 10 thresholds apply to σ̂</b>.")}</p></div>'
        f'<div style="flex:.95;font-size:19px"><b>{t("Ví dụ tính tay (9 phần dư)", "Hand example (9 residuals)")}</b><div class="mono" style="font-size:17px;margin:6px 0">r = {resid}</div>'
        f'<div>{t("median(r) = 0", "median(r) = 0")}<br>|r − 0| {t("đã sắp", "sorted")} = {absd}<br>MAD = median = <b>1</b><br>σ̂ = 1 / 0.6745 = <b>1.48</b> → &lt; 5.5 → {t("không khử nhiễu", "no denoising")}</div>'
        f'<table class="tbl" style="margin-top:8px;font-size:17px"><tr><th>σ̂</th><th>{t("Xử lý", "Action")}</th></tr><tr><td>&lt; 5.5</td><td>{t("không làm gì", "nothing")}</td></tr><tr><td>5.5 – 10</td><td>Gaussian 3×3</td></tr><tr><td>≥ 10</td><td>Median 3 + Gaussian</td></tr></table></div></div>', "blue")
    # --- glare lane
    glare = card(t("Cổng 2 · Lóa sáng (glare)", "Gate 2 · Specular glare"),
        f'<div class="row" style="gap:16px;align-items:center">{imc("glare_in", t("Ảnh có vệt lóa", "Image with glare"), 170, 170)}{arrow("right","slate",30)}{imc("glare_mask", t("Mask: V &gt; 238 và S &lt; 38", "Mask: V &gt; 238 and S &lt; 38"), 170, 170)}{arrow("right","slate",30)}{imc("glare_out", t("Sau khi làm mượt cục bộ", "After local smoothing"), 170, 170)}'
        f'<div style="flex:1;font-size:19px"><p style="margin:0 0 6px">{t("Tỷ lệ glare ở vùng giữa (14–86%) trong foreground:", "Glare ratio in the central region (14–86%) of the foreground:")} <b>{G["ratio"]*100:.2f}%</b></p>'
        f'<p style="margin:0">{t("Chỉ xử lý khi <b>0.3% ≤ tỷ lệ ≤ 22%</b>: giãn mask 5×5, thay bằng Gaussian 11×11 (σ 2.5).", "Only repaired when <b>0.3% ≤ ratio ≤ 22%</b>: dilate the mask 5×5, replace with Gaussian 11×11 (σ 2.5).")}</p></div></div>', "amber")
    # --- contrast lane
    contrast = card(t("Cổng 3 · Tương phản thấp", "Gate 3 · Low contrast"),
        f'<div class="row" style="gap:16px;align-items:center">{imc("contrast_in", t("Ảnh thiếu tương phản", "Low-contrast image"), 170, 170)}{arrow("right","slate",30)}{imc("contrast_out", t("Kéo giãn P2–P98 + CLAHE nhẹ", "P2–P98 stretch + mild CLAHE"), 170, 170)}'
        f'<div style="flex:1;font-size:19px"><p style="margin:0 0 6px">{t("Đo trên kênh <b>L*</b> (LAB) của foreground:", "Measured on the foreground <b>L*</b> channel (LAB):")}</p>'
        f'<div class="mono" style="font-size:18px">std(L*) = <b>{C["std"]:.1f}</b> &lt; 38 ✔<br>P95 − P5 = <b>{C["span"]:.0f}</b> &lt; 132 ✔</div>'
        f'<p style="margin:6px 0 0">{t("Chỉ cần <b>một</b> điều kiện đúng → phục hồi (CLAHE clip 1.55, lưới 8×8) và chỉ ghi vào pixel foreground.", "<b>Either</b> condition true → restore (CLAHE clip 1.55, 8×8 tiles), writing only foreground pixels.")}</p></div></div>', "teal")
    # --- evidence bar chart Table 5 sigma=10
    row = t5.iloc[2]
    vals = [("Raw (HSV+LBP+HOG)", float(row.iloc[1]), "#94a3b8"), (t("CLAHE luôn bật", "Always-on CLAHE"), float(row.iloc[2]), "#dc2626"), (t("Chỉ làm mờ có điều kiện", "Conditional blur only"), float(row.iloc[3]), "#d97706"), (t("Quality-Gated (đề xuất)", "Quality-Gated (proposed)"), float(row.iloc[4]), "#15803d")]
    cs = svg_open(1030, 4 * 44 + 8)
    for i, (n, v, col) in enumerate(vals):
        y = i * 44 + 4
        cs += stext(0, y + 27, n, 19, "#0f172a", 700) + srect(300, y, 660, 32, "#e2e8f0", "none", 6) + srect(300, y, 660 * v, 32, col, "none", 6) + stext(300 + 660 * v + 10 if v < .85 else 300 + 660 * v - 10, y + 24, f"{v:.4f}", 20, "#0f172a" if v < .85 else "#fff", 800, "start" if v < .85 else "end")
    cs += "</svg>"
    ev = card(t("Bằng chứng (Table 5): nhiễu σ = 10 → Macro-F1", "Evidence (Table 5): noise σ = 10 → Macro-F1"), cs +
              f'<p class="small muted">{t("Làm mọi thứ lúc nào cũng tốt hơn? Không — CLAHE luôn bật còn kém hơn không xử lý. Đây là mô phỏng nhiễu trên ảnh test, không phải ảnh camera thực.", "Is more processing always better? No — always-on CLAHE is worse than no processing. This is simulated noise on test images, not real camera images.")}</p>', "green")
    flow = (f'<div class="row" style="align-items:center;justify-content:center;gap:8px;margin-bottom:14px">' +
            "".join(x for x in [pill(t("Ảnh 256×256", "256×256 image"), "slate", True), arrow("right", "slate", 30), pill(t("Cổng 1 nhiễu", "Gate 1 noise"), "blue", True), arrow("right", "slate", 30), pill(t("Cổng 2 lóa", "Gate 2 glare"), "amber", True), arrow("right", "slate", 30), pill(t("Cổng 3 tương phản", "Gate 3 contrast"), "teal", True), arrow("right", "slate", 30), pill(t("Ảnh đã xử lý", "Processed image"), "slate", True)]) + "</div>"
            f'<div class="small muted" style="text-align:center;margin-bottom:12px">{t("Mỗi cổng <b>tự kiểm tra rồi mới quyết định</b>; ảnh tốt đi qua gần như nguyên vẹn.", "Each gate <b>checks first, then decides</b>; a good image passes through almost unchanged.")}</div>')
    foot = t("Code: <span class='mono'>preprocessing.apply_adaptive_quality_preprocessing</span>, <span class='mono'>_estimate_noise_sigma_mad</span> (σ̂ = MAD/0.6745). Biểu đồ: Table 5 (", "Code: <span class='mono'>preprocessing.apply_adaptive_quality_preprocessing</span>, <span class='mono'>_estimate_noise_sigma_mad</span> (σ̂ = MAD/0.6745). Chart: Table 5 (") + SNAPSHOT["name"] + "). " + syn(lang)
    return page(lang, t("Hình F07 · Tiền xử lý (2/2)", "Figure F07 · Preprocessing (2/2)"),
        t("Ba cổng chất lượng ảnh: kiểm tra trước, xử lý sau", "Three image-quality gates: check first, process later"),
        t("Ngưỡng, ví dụ tính tay và kết quả thật của code trên ảnh minh họa.", "Thresholds, a hand-computed example and the real code’s results on illustrative images."),
        flow + noise + '<div style="height:16px"></div>' + glare + '<div style="height:16px"></div>' + contrast + '<div style="height:16px"></div>' + ev, foot)
FIGS.append(("F07", "quality_gates_three", f07, True))

# =============================================================== F08 feature ledger
def f08(lang):
    t = t_factory(lang)
    q = META["q7"]
    def mini_hist(vals, col):
        m = max(vals) or 1
        s = svg_open(120, 60)
        for i, v in enumerate(vals):
            h = v / m * 54
            s += f'<rect x="{i*7.4:.1f}" y="{58-h:.1f}" width="6" height="{h:.1f}" fill="{col}"/>'
        return s + "</svg>"
    hh = META["hsv_hist_h"]
    patch_shapes = ('<rect x="1" y="1" width="62" height="62" fill="none" stroke="#b45309" stroke-width="2.2"/><rect x="65" y="1" width="62" height="62" fill="none" stroke="#b45309" stroke-width="2.2"/>'
                    '<rect x="1" y="65" width="62" height="62" fill="none" stroke="#b45309" stroke-width="2.2"/><rect x="65" y="65" width="62" height="62" fill="none" stroke="#b45309" stroke-width="2.2"/>'
                    '<rect x="32" y="32" width="64" height="64" fill="rgba(180,83,9,.15)" stroke="#92400e" stroke-width="3"/>')
    mgct_shapes = ('<rect x="1" y="1" width="126" height="126" fill="none" stroke="#be185d" stroke-width="3"/><line x1="64" y1="1" x2="64" y2="127" stroke="#be185d" stroke-width="2.2"/><line x1="1" y1="64" x2="127" y2="64" stroke="#be185d" stroke-width="2.2"/>')
    hog_shapes = "".join(f'<line x1="{i*16}" y1="0" x2="{i*16}" y2="128" stroke="#4338ca" stroke-width="1"/><line x1="0" y1="{i*16}" x2="128" y2="{i*16}" stroke="#4338ca" stroke-width="1"/>' for i in range(1, 8))
    rows = [
        ("teal", "HSV", 52, t("Phân bố màu: Hue, Saturation, Value", "Colour distribution: Hue, Saturation, Value"), "16 + 16 + 16 + 4", t("3 histogram 16 bin + 4 giá trị trung bình", "3 × 16-bin histograms + 4 means"), mini_hist(hh, "#0f766e")),
        ("blue", "CIE-LAB", 57, t("Độ sáng L* tách khỏi màu a*, b*", "Lightness L* separated from colour a*, b*"), "3×16 + 3×3", t("3 histogram 16 bin + (mean, std, skewness) mỗi kênh", "3 × 16-bin histograms + (mean, std, skewness) per channel"),
            '<svg width="120" height="60" viewBox="0 0 120 60"><defs><linearGradient id="gl"><stop offset="0" stop-color="#000"/><stop offset="1" stop-color="#fff"/></linearGradient><linearGradient id="ga"><stop offset="0" stop-color="#16a34a"/><stop offset="1" stop-color="#dc2626"/></linearGradient><linearGradient id="gb"><stop offset="0" stop-color="#2563eb"/><stop offset="1" stop-color="#facc15"/></linearGradient></defs>'
            '<rect x="0" y="2" width="120" height="16" rx="4" fill="url(#gl)" stroke="#94a3b8"/><rect x="0" y="22" width="120" height="16" rx="4" fill="url(#ga)"/><rect x="0" y="42" width="120" height="16" rx="4" fill="url(#gb)"/></svg>'),
        ("violet", "LBP", 28, t("Kết cấu bề mặt cục bộ", "Local surface texture"), "10 + 10 + 8", t("riu2 ở 128×128 · riu2 ở 64×64 · 8 bin vi tương phản", "riu2 at 128×128 · riu2 at 64×64 · 8-bin micro-contrast"), im("lbp_map", 60, 60)),
        ("amber", t("5-Patch", "5-Patch"), 45, t("Vị trí tổn thương: 4 góc + giữa", "Where the lesion sits: 4 corners + centre"), "5 × 9", t("5 vùng × 9 thống kê màu/cạnh", "5 zones × 9 colour/edge stats"), overlay("img128", 60, patch_shapes)),
        ("slate", t("Quality q", "Quality q"), 7, t("Tình trạng quang học của ảnh", "Optical condition of the photo"), "7", t("sáng, biến thiên, tối, lóa, nét, entropy LBP, HOG TB", "brightness, spread, shadow, glare, sharpness, LBP entropy, mean HOG"), '<svg width="120" height="60" viewBox="0 0 120 60">' + "".join(srect(i * 17, 56 - 8 - i * 6, 14, 8 + i * 6, "#64748b", "none", 3) for i in range(7)) + "</svg>"),
        ("pink", "MGCT", 50, t("Màu + cạnh ở nhiều mức không gian", "Colour + edges at several spatial levels"), "5 × 10", t("toàn ảnh + 4 góc phần tư × 10 thống kê", "whole image + 4 quadrants × 10 stats"), overlay("img128", 60, mgct_shapes)),
        ("blue", "HOG", 1764, t("Hướng và hình dạng của cạnh", "Direction and shape of edges"), "7 × 7 × 36", t("49 block (2×2 cell × 9 hướng)", "49 blocks (2×2 cells × 9 orientations)"), overlay("gray128", 60, hog_shapes)),
    ]
    trs = ""
    for tone, name, d, meaning, formula, how, vis in rows:
        col = PAL[tone]
        trs += (f'<tr><td><span class="tone-{tone}"><span class="pill solid">{name}</span></span></td>'
                f'<td style="width:130px">{vis}</td><td style="font-weight:700">{meaning}<div class="small muted" style="font-weight:500">{how}</div></td>'
                f'<td class="mono" style="font-size:18px;white-space:nowrap">{formula}</td><td style="text-align:right;font-weight:800;font-size:24px;color:{col}">{d:,} D</td></tr>')
    tbl = (f'<table class="tbl"><tr><th>{t("Nhánh", "Branch")}</th><th></th><th>{t("Nó “nhìn” thấy gì", "What it “sees”")}</th><th>{t("Cấu tạo", "Composition")}</th><th style="text-align:right">{t("Số chiều", "Dims")}</th></tr>{trs}</table>')
    # stacked bar
    segs = [("HSV", 52, "#0f766e"), ("LAB", 57, "#2563eb"), ("LBP", 28, "#6d28d9"), ("5P", 45, "#b45309"), ("q", 7, "#475569"), ("MGCT", 50, "#be185d")]
    bar = svg_open(1030, 150)
    bar += stext(0, 24, t("Thanh tỉ lệ: 2,003 chiều", "Proportion bar: 2,003 dimensions"), 20, "#0f172a", 800)
    x = 0; wtot = 1030
    for n, v, c in segs + [("HOG", 1764, "#4338ca")]:
        w = wtot * v / 2003
        bar += srect(x, 36, w - 2, 44, c, "none", 4)
        if w > 100: bar += stext(x + w / 2 - 1, 65, f"{n}  {v:,}", 21, "#fff", 800, "middle")
        x += w
    # bracket for non-HOG
    wn = wtot * 239 / 2003
    bar += sline(0, 92, wn - 2, 92, "#0f172a", 3) + stext(wn / 2, 118, "239 D", 21, "#0f172a", 800, "middle")
    bar += stext(wn + 12, 118, t("← 6 nhánh không phải HOG", "← six non-HOG branches"), 18, "#475569", 700)
    bar += sline(wn + 4, 92, wtot, 92, "#4338ca", 3) + stext((wn + wtot) / 2, 118, t("HOG = 1,764 D (88.1%)", "HOG = 1,764 D (88.1%)"), 21, "#4338ca", 800, "middle") + "</svg>"
    sumc = card(t("Cộng lại", "Adding up"), bar + eq("52 + 57 + 28 + 45 + 7 + 50 = 239 &nbsp;|&nbsp; 239 + 1,764 = 2,003 &nbsp;|&nbsp; 1,764 / 239 ≈ 7.38", "violet"), "violet")
    foot = t("Số chiều: <span class='mono'>config.FEATURE_BRANCH_DIMS</span>; trích xuất: <span class='mono'>features.extract_fast_all_branches</span> (mọi nhánh tính trên ảnh 128×128, dùng chung một lần Sobel). ", "Dimensions: <span class='mono'>config.FEATURE_BRANCH_DIMS</span>; extraction: <span class='mono'>features.extract_fast_all_branches</span> (all branches on the 128×128 image, one shared Sobel pass). ") + syn(lang)
    return page(lang, t("Hình F08 · Đặc trưng (1/4)", "Figure F08 · Features (1/4)"),
        t("Bảy nhánh đặc trưng → vector 2,003 chiều", "Seven feature branches → a 2,003-dimensional vector"),
        t("Biến một bức ảnh thành 2,003 con số: mỗi nhánh trả lời một câu hỏi khác nhau.", "Turning one photo into 2,003 numbers: each branch answers a different question."), tbl + '<div style="height:16px"></div>' + sumc, foot)
FIGS.append(("F08", "seven_branches_ledger", f08, False))

# =============================================================== F09 LBP
def f09(lang):
    t = t_factory(lang)
    lbp = META["lbp28"]
    def pix(vals, cs=70, hi=None):
        s = svg_open(3 * cs + 4, 3 * cs + 4)
        for i, v in enumerate(vals):
            y, x = divmod(i, 3)
            fill = "#fef3c7" if i == 4 else ("#dcfce7" if (hi and hi[i]) else "#fee2e2" if hi else "#f1f5f9")
            if i == 4: fill = "#fde68a"
            s += srect(x * cs + 2, y * cs + 2, cs, cs, fill, "#64748b", 6, 2) + stext(x * cs + 2 + cs / 2, y * cs + 2 + cs / 2 + 8, str(v), 26, "#0f172a", 800, "middle")
        return s + "</svg>"
    patch = [60, 58, 57, 44, 52, 55, 41, 38, 40]       # TL T TR / L C R / BL B BR
    center = 52
    order = [(0, "TL"), (1, "T"), (2, "TR"), (5, "R"), (8, "BR"), (7, "B"), (6, "BL"), (3, "L")]   # code bit 0..7 per _lbp_code
    bits = [1 if patch[i] >= center else 0 for i, _ in order]
    code = sum(b << k for k, b in enumerate(bits))
    hi = [None] * 9
    for (i, _), b in zip(order, bits): hi[i] = b
    def trans(b): return sum(b[i] != b[(i + 1) % 8] for i in range(8))
    def bitstrip(b, col):
        s = svg_open(8 * 52 + 4, 56)
        for i, v in enumerate(b):
            s += srect(i * 52 + 2, 2, 48, 48, "#0f172a" if v else "#fff", "#64748b", 6, 2) + stext(i * 52 + 26, 36, str(v), 24, "#fff" if v else "#0f172a", 800, "middle")
        return s + "</svg>"
    s1 = card(t("① So sánh 8 hàng xóm với pixel giữa", "① Compare the 8 neighbours with the centre pixel"),
        f'<div class="row" style="gap:22px;align-items:center"><div class="imc">{pix(patch, 66, hi)}<div class="cap">{t("Vùng 3×3 (xám). Giữa = 52", "3×3 grey patch. Centre = 52")}</div></div>'
        f'<div style="flex:1;font-size:19.5px">{t("Hàng xóm <b>≥ giữa</b> → bit <b>1</b> (xanh), ngược lại → <b>0</b> (đỏ). Đọc theo vòng: TL, T, TR, R, BR, B, BL, L.", "Neighbour <b>≥ centre</b> → bit <b>1</b> (green), else <b>0</b> (red). Read around the ring: TL, T, TR, R, BR, B, BL, L.")}'
        f'<div style="margin-top:8px">{bitstrip(bits, "#0f172a")}</div>'
        + eq(f"code = {' + '.join(f'{b}·{2**k}' for k, b in enumerate(bits) if b)} = {code}", "violet") + '</div></div>', "violet")
    ex = [("00001111", [1, 1, 1, 1, 0, 0, 0, 0]), ("01010101", [1, 0, 1, 0, 1, 0, 1, 0])]
    exr = ""
    for name, b in ex:
        tr = trans(b); uni = tr <= 2
        exr += (f'<div class="card tone-{"green" if uni else "red"} flat" style="padding:10px 14px">{bitstrip(b, "")}<div style="margin-top:6px;font-size:19.5px">{t("Số lần đổi bit quanh vòng", "Bit changes around the ring")} = <b>{tr}</b> '
                f'→ {"<span class=ok>" + t("đồng nhất (uniform) → bin = số bit 1 = ", "uniform → bin = number of 1-bits = ") + str(sum(b)) + "</span>" if uni else "<span class=no>" + t("không đồng nhất → bin 9", "non-uniform → bin 9") + "</span>"}</div></div>')
    s2 = card(t("② Rút gọn 256 mã còn 10 nhóm (riu2)", "② Reduce 256 codes to 10 bins (riu2)"),
        f'<div class="grid2" style="gap:14px">{exr}</div>'
        f'<p style="margin:10px 0 0;font-size:19px">{t("<b>riu2</b> = rotation-invariant uniform: xoay lá không đổi nhóm; mẫu “mượt” (≤ 2 lần đổi bit) vào bin 0–8, mẫu lộn xộn vào bin 9.", "<b>riu2</b> = rotation-invariant uniform: rotating the leaf does not change the bin; “smooth” patterns (≤ 2 bit changes) go to bins 0–8, messy ones to bin 9.")}</p>', "amber")
    s3 = f'<div class="grid2" style="gap:16px">' + card(t("③ Bản đồ LBP thật của lá minh họa", "③ Real LBP map of the illustrative leaf"), f'<div class="imc">{im("lbp_map", 330, 330)}</div><div class="cap">{t("Màu = bin riu2 (0–9) của từng pixel", "Colour = riu2 bin (0–9) of each pixel")}</div>', "blue")
    seg = [("LBP 128×128 (10)", lbp[:10], "#6d28d9"), ("LBP 64×64 (10)", lbp[10:20], "#2563eb"), (t("Vi tương phản (8)", "Micro-contrast (8)"), lbp[20:], "#b45309")]
    cs = svg_open(500, 3 * 105 + 10)
    for k, (nm, vals, col) in enumerate(seg):
        y0 = k * 105
        cs += stext(0, y0 + 20, nm, 18, col, 800)
        m = max(vals) or 1
        n = len(vals); bw = 480 / n
        for i, v in enumerate(vals):
            h = v / m * 62
            cs += srect(i * bw + 2, y0 + 30 + 62 - h, bw - 5, h, col, "none", 3)
        cs += stext(2, y0 + 30 + 62 + 16, "0", 15, "#64748b", 600) 
    cs += "</svg>"
    s3 += card(t("④ 28 chiều = 10 + 10 + 8 (giá trị thật)", "④ 28 dims = 10 + 10 + 8 (real values)"), cs, "teal") + "</div>"
    nt = note(t("<b>Lưu ý:</b> “LBP 64×64” là LBP 8 hàng xóm tính trên ảnh đã thu nhỏ còn 64×64 (tầm nhìn thô hơn), không phải LBP bán kính 2 theo vòng tròn.", "<b>Note:</b> the “64×64 LBP” is the 8-neighbour LBP computed on a 64×64 down-scaled image (a coarser view), not a circular radius-2 LBP."), "info")
    foot = t("Code: <span class='mono'>features._lbp_code</span>, <span class='mono'>_LBP_RIU2_LUT</span>, <span class='mono'>fast_vectorized_lbp_28d</span>. Ví dụ 3×3 là số liệu dạy học tự đặt. ", "Code: <span class='mono'>features._lbp_code</span>, <span class='mono'>_LBP_RIU2_LUT</span>, <span class='mono'>fast_vectorized_lbp_28d</span>. The 3×3 example is a hand-made teaching example. ") + syn(lang)
    return page(lang, t("Hình F09 · Đặc trưng (2/4)", "Figure F09 · Features (2/4)"),
        t("LBP: đọc kết cấu bằng cách so sánh hàng xóm", "LBP: reading texture by comparing neighbours"),
        t("Từ vùng 3×3 → mã 8 bit → 10 nhóm → histogram 28 chiều.", "From a 3×3 patch → 8-bit code → 10 bins → a 28-dimensional histogram."),
        s1 + '<div style="height:16px"></div>' + s2 + '<div style="height:16px"></div>' + s3 + '<div style="height:14px"></div>' + nt, foot)
FIGS.append(("F09", "lbp_texture_walkthrough", f09, False))

# =============================================================== F10 HOG
def f10(lang):
    t = t_factory(lang)
    cells = np.array(META["hog_cells"])           # 8x8x9 normalised
    # toy sobel
    patch = np.array([[20, 30, 60], [18, 34, 66], [22, 40, 70]], float)
    Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]); Ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    gx = float((Kx * patch).sum()); gy = float((Ky * patch).sum()); mag = math.hypot(gx, gy); ang = math.degrees(math.atan2(gy, gx)) % 180
    bf = ang / 20; b0 = int(bf) % 9; b1 = (b0 + 1) % 9; w1 = bf - int(bf); w0 = 1 - w1
    def mat(m, cs=54, fmt="{:.0f}"):
        n = len(m); sv = svg_open(3 * cs + 4, 3 * cs + 4)
        for y in range(3):
            for x in range(3):
                sv += srect(x * cs + 2, y * cs + 2, cs, cs, "#fff", "#64748b", 5, 2) + stext(x * cs + 2 + cs / 2, y * cs + 2 + cs / 2 + 7, fmt.format(m[y][x]), 21, "#0f172a", 800, "middle")
        return sv + "</svg>"
    s1 = card(t("① Sobel: đo độ dốc sáng theo x và y", "① Sobel: measure brightness slope along x and y"),
        f'<div class="row" style="gap:12px;align-items:center;justify-content:space-between"><div class="imc">{mat(patch.tolist())}<div class="cap">{t("Vùng 3×3 (xám)", "3×3 grey patch")}</div></div><div style="font-size:30px;font-weight:800">⊛</div>'
        f'<div class="imc">{mat(Kx.tolist())}<div class="cap">G<sub>x</sub></div></div><div class="imc">{mat(Ky.tolist())}<div class="cap">G<sub>y</sub></div></div>'
        f'<div style="flex:1;font-size:19.5px;min-width:250px">g<sub>x</sub> = <b>{gx:.0f}</b>, g<sub>y</sub> = <b>{gy:.0f}</b><br>{t("độ lớn", "magnitude")} = √(g<sub>x</sub>²+g<sub>y</sub>²) = <b>{mag:.1f}</b><br>{t("góc (0–180°)", "angle (0–180°)")} = <b>{ang:.1f}°</b></div></div>', "blue")
    # 9 bins diagram
    bs = svg_open(560, 190)
    for i in range(9):
        on0, on1 = i == b0, i == b1
        h = 110 * (w0 if on0 else w1 if on1 else 0)
        bs += srect(i * 60 + 6, 26 + 110 - h, 50, max(h, 0), "#2563eb" if on0 else "#7c3aed", "none", 5) + srect(i * 60 + 6, 26, 50, 110, "none", "#cbd5e1", 5, 2)
        bs += stext(i * 60 + 31, 160, f"{i*20}°", 18, "#0f172a", 700, "middle") + stext(i * 60 + 31, 182, f"bin {i}", 15, "#64748b", 600, "middle")
    bs += stext(0, 18, t(f"Độ lớn {mag:.0f} chia cho 2 bin gần nhất theo góc {ang:.0f}°", f"Magnitude {mag:.0f} is split between the 2 nearest bins for angle {ang:.0f}°"), 18, "#0f172a", 800)
    bs += "</svg>"
    s2 = card(t("② Bỏ phiếu vào 9 hướng (mỗi bin 20°)", "② Vote into 9 orientations (20° each)"),
        f'<div class="row" style="gap:20px;align-items:center"><div>{bs}</div><div style="flex:1;font-size:19.5px">{t("Góc chỉ tính 0–180° (không phân biệt chiều). Bin thấp nhận", "Angle is unsigned, 0–180°. The lower bin gets")} <b>{w0:.2f}</b>, {t("bin kế tiếp nhận", "the next bin gets")} <b>{w1:.2f}</b>.</div></div>', "violet")
    # cell glyph overlay
    shapes = ""
    for cy in range(8):
        for cx in range(8):
            ox, oy = cx * 16 + 8, cy * 16 + 8
            for b in range(9):
                v = cells[cy][cx][b]
                if v < 0.08: continue
                a = math.radians((b + 0.5) * 20 + 90); L = 7.2 * v
                shapes += f'<line x1="{ox - L*math.cos(a):.2f}" y1="{oy - L*math.sin(a):.2f}" x2="{ox + L*math.cos(a):.2f}" y2="{oy + L*math.sin(a):.2f}" stroke="#fde047" stroke-width="1.15" stroke-linecap="round"/>'
    grid = "".join(f'<line x1="{i*16}" y1="0" x2="{i*16}" y2="128" stroke="#fff" stroke-opacity=".5" stroke-width=".6"/><line x1="0" y1="{i*16}" x2="128" y2="{i*16}" stroke="#fff" stroke-opacity=".5" stroke-width=".6"/>' for i in range(1, 8))
    blk = '<rect x="16.5" y="16.5" width="31" height="31" fill="rgba(239,68,68,.20)" stroke="#ef4444" stroke-width="1.6"/><rect x="32.5" y="16.5" width="31" height="31" fill="none" stroke="#f97316" stroke-width="1.4" stroke-dasharray="3 2"/>'
    s3 = card(t("③ Mỗi ô 16×16 có histogram 9 hướng; ④ gộp thành khối 2×2 ô", "③ Each 16×16 cell has a 9-orientation histogram; ④ merged into 2×2-cell blocks"),
        f'<div class="row" style="gap:20px;align-items:center"><div class="imc"><div style="background:#000;border-radius:10px">{overlay("sobel_mag" if False else "gray128", 380, grid + shapes + blk)}</div><div class="cap">{t("Que vàng = hướng cạnh trong từng ô (thật, từ code)", "Yellow sticks = edge direction in each cell (real, from code)")}</div></div>'
        f'<div style="flex:1;font-size:19.5px"><p style="margin:0 0 8px">{t("Ảnh xám 128×128 = <b>8×8 ô</b> (mỗi ô 16×16 px).", "128×128 grey image = <b>8×8 cells</b> (16×16 px each).")}</p>'
        f'<p style="margin:0 0 8px">{t("Khối <b>2×2 ô</b> × 9 hướng = <b>36 số</b>; trượt từng ô → <b>7×7 = 49 khối</b>.", "A <b>2×2-cell</b> block × 9 orientations = <b>36 numbers</b>; sliding one cell at a time → <b>7×7 = 49 blocks</b>.")}</p>'
        + eq("49 × 36 = 1,764", "blue") + '</div></div>', "teal")
    v = np.array([3.0, 4.0, 0.0, 12.0]); n1 = v / np.linalg.norm(v); cl = np.minimum(n1, .2); n2 = cl / np.linalg.norm(cl)
    fm = lambda a: "[" + ", ".join(f"{x:.2f}" for x in a) + "]"
    rows4 = [(t("Ban đầu", "Start"), f"[{', '.join(f'{x:.1f}' for x in v)}]", t("4 số của một khối", "4 numbers of one block")),
             (t("① chia cho chuẩn L2 (= 13)", "① divide by the L2 norm (= 13)"), fm(n1), t("độ dài vector = 1", "vector length = 1")),
             (t("② cắt mỗi số ở 0.2", "② clip every value at 0.2"), fm(cl), t("số lớn 0.92 bị hạ xuống 0.20", "the large 0.92 is cut down to 0.20")),
             (t("③ chuẩn hóa L2 lần nữa", "③ L2-normalise again"), "<b>" + fm(n2) + "</b>", t("kết quả đưa vào vector HOG", "result stored in the HOG vector"))]
    s4 = card(t("⑤ Chuẩn hóa L2-Hys trong mỗi khối", "⑤ L2-Hys normalisation inside each block"),
        f'<div style="font-size:19.5px;margin-bottom:6px">{t("Ví dụ khối chỉ có 4 số (khối thật có 36):", "Example block with just 4 numbers (a real block has 36):")}</div>'
        '<table class="tbl">' + "".join(f'<tr><td style="width:300px;font-weight:700">{a}</td><td class="mono" style="font-size:19px">{b}</td><td class="muted small">{c}</td></tr>' for a, b, c in rows4) + '</table>'
        f'<p class="small muted" style="margin-top:8px">{t("Cắt ở 0.2 ngăn một gradient quá lớn lấn át cả khối.", "Clipping at 0.2 stops one huge gradient from dominating the block.")}</p>', "amber")
    foot = t("Code: <span class='mono'>features.compute_hog_128</span> (Sobel dùng chung, bin 20° nội suy tuyến tính, 7×7 khối chồng lấn, L2-Hys 0.2). Que hướng: tính lại từ ảnh minh họa. ", "Code: <span class='mono'>features.compute_hog_128</span> (shared Sobel, 20° bins with linear interpolation, 7×7 overlapping blocks, L2-Hys 0.2). Orientation sticks recomputed from the illustrative image. ") + syn(lang)
    return page(lang, t("Hình F10 · Đặc trưng (3/4)", "Figure F10 · Features (3/4)"),
        t("HOG: mô tả hướng của đường biên", "HOG: describing edge directions"),
        t("Nhánh lớn nhất (1,764 D): Sobel → bỏ phiếu 9 hướng → ô 16×16 → khối 2×2 → chuẩn hóa.", "The largest branch (1,764 D): Sobel → 9-orientation votes → 16×16 cells → 2×2 blocks → normalisation."),
        s1 + '<div style="height:16px"></div>' + s2 + '<div style="height:16px"></div>' + s3 + '<div style="height:16px"></div>' + s4, foot)
FIGS.append(("F10", "hog_edges_walkthrough", f10, False))

# =============================================================== F11 spatial & quality vector
def f11(lang):
    t = t_factory(lang)
    q = META["q7"]
    names7 = [("μ<sub>V</sub>", t("Độ sáng trung bình (V)", "Mean brightness (V)")), ("σ<sub>V</sub>", t("Độ biến thiên của V", "Spread of V")),
              (t("r<sub>tối</sub>", "r<sub>shadow</sub>"), t("Tỷ lệ pixel tối (V &lt; 40)", "Share of dark pixels (V &lt; 40)")),
              (t("r<sub>lóa</sub>", "r<sub>glare</sub>"), t("Tỷ lệ nghi lóa (V&gt;240, S&lt;35, vùng giữa)", "Share of suspected glare (V&gt;240, S&lt;35, centre)")),
              ("Var<sub>Lap</sub>", t("Độ nét: phương sai Laplacian ÷ 1000", "Sharpness: Laplacian variance ÷ 1000")), ("H<sub>LBP</sub>", t("Entropy của histogram LBP 10 bin", "Entropy of the 10-bin LBP histogram")),
              ("μ<sub>HOG</sub>", t("Giá trị HOG trung bình", "Mean HOG value"))]
    p5 = ('<rect x="1" y="1" width="63" height="63" fill="rgba(180,83,9,.18)" stroke="#b45309" stroke-width="2.4"/><text x="6" y="15" font-size="13" font-weight="800" fill="#7c2d12" text-anchor="start" stroke="#fff" stroke-width="3" paint-order="stroke">TL</text>'
          '<rect x="64" y="1" width="63" height="63" fill="rgba(180,83,9,.18)" stroke="#b45309" stroke-width="2.4"/><text x="122" y="15" font-size="13" font-weight="800" fill="#7c2d12" text-anchor="end" stroke="#fff" stroke-width="3" paint-order="stroke">TR</text>'
          '<rect x="1" y="64" width="63" height="63" fill="rgba(180,83,9,.18)" stroke="#b45309" stroke-width="2.4"/><text x="6" y="121" font-size="13" font-weight="800" fill="#7c2d12" text-anchor="start" stroke="#fff" stroke-width="3" paint-order="stroke">BL</text>'
          '<rect x="64" y="64" width="63" height="63" fill="rgba(180,83,9,.18)" stroke="#b45309" stroke-width="2.4"/><text x="122" y="121" font-size="13" font-weight="800" fill="#7c2d12" text-anchor="end" stroke="#fff" stroke-width="3" paint-order="stroke">BR</text>'
          '<rect x="32" y="32" width="64" height="64" fill="none" stroke="#fff" stroke-width="4"/><rect x="32" y="32" width="64" height="64" fill="none" stroke="#7c2d12" stroke-width="2" stroke-dasharray="5 3"/><text x="64" y="68" font-size="12" font-weight="800" fill="#fff" stroke="#7c2d12" stroke-width=".6" text-anchor="middle">C</text>')
    mg = ('<rect x="1" y="1" width="126" height="126" fill="none" stroke="#be185d" stroke-width="3.4"/><rect x="2" y="2" width="62" height="62" fill="rgba(190,24,93,.15)" stroke="#be185d" stroke-width="1.8"/>'
          '<rect x="64" y="2" width="62" height="62" fill="rgba(190,24,93,.08)" stroke="#be185d" stroke-width="1.8"/><rect x="2" y="64" width="62" height="62" fill="rgba(190,24,93,.08)" stroke="#be185d" stroke-width="1.8"/><rect x="64" y="64" width="62" height="62" fill="rgba(190,24,93,.15)" stroke="#be185d" stroke-width="1.8"/>'
          '<text x="64" y="68" font-size="12" font-weight="800" fill="#fff" stroke="#9d174d" stroke-width=".6" text-anchor="middle">ALL</text>')
    stats9 = [t("mean H", "mean H"), t("mean S", "mean S"), t("std S", "std S"), "mean L*", "mean a*", "std a*", "mean b*", t("std xám", "std gray"), t("mean cạnh", "mean edge")]
    stats10 = [t("mean/std S", "mean/std S"), "mean/std a*", "mean/std b*", t("mean/std gradient", "mean/std gradient"), t("tương quan chroma↔gradient", "corr(chroma, gradient)"), t("% pixel gradient &gt; 60", "% pixels with gradient &gt; 60")]
    lst = lambda L: "<ul style='margin:6px 0 0;padding-left:20px;font-size:18px;columns:1'>" + "".join(f"<li style='margin:1px 0'>{x}</li>" for x in L) + "</ul>"
    a = card("5-Patch · 5 × 9 = 45 D", f'<div class="row" style="gap:16px;align-items:center">{overlay("img128", 214, p5, px=False)}<div style="flex:1;font-size:19px">{t("4 góc 64×64 + 1 ô giữa 64×64 (hàng/cột 32–96). Mỗi vùng tính 9 thống kê:", "Four 64×64 corners + one 64×64 centre window (rows/cols 32–96). Each zone has 9 statistics:")}{lst(stats9)}</div></div>'
             f'<p class="small muted" style="margin-top:8px">{t("Giữ lại <b>vị trí</b>: đốm nâu ở giữa khác đốm nâu ở rìa.", "Keeps <b>location</b>: brown spots in the centre differ from brown spots at the edge.")}</p>', "amber")
    b = card("MGCT · 5 × 10 = 50 D", f'<div class="row" style="gap:16px;align-items:center">{overlay("img128", 214, mg)}<div style="flex:1;font-size:19px">{t("Toàn ảnh + 4 góc phần tư (chồng lấn với 5-Patch về hình học nhưng thống kê khác). 10 thống kê/vùng:", "Whole image + 4 quadrants. Different statistics from 5-Patch. 10 stats per region:")}{lst(stats10)}</div></div>'
             f'<p class="small muted" style="margin-top:8px">{t("Kết hợp <b>màu</b> và <b>độ gắt của cạnh</b> ở nhiều mức không gian.", "Combines <b>colour</b> and <b>edge strength</b> at several spatial levels.")}</p>', "pink")
    qrows = "".join(f'<tr><td style="width:84px;font-weight:800">{s}</td><td>{d}</td><td class="mono" style="text-align:right;font-weight:700">{v:.4f}</td></tr>' for (s, d), v in zip(names7, q))
    c = card(t("Quality vector q · 7 D (không mô tả bệnh, mô tả ảnh)", "Quality vector q · 7 D (describes the photo, not the disease)"),
             f'<table class="tbl"><tr><th>{t("Ký hiệu", "Symbol")}</th><th>{t("Ý nghĩa", "Meaning")}</th><th style="text-align:right">{t("Giá trị trên lá minh họa", "Value on the illustrative leaf")}</th></tr>{qrows}</table><p class="small muted" style="margin-top:8px">{t("Lưu ý: ảnh minh họa có nền studio rất sáng nên r<sub>lóa</sub> cao; đây không phải giá trị điển hình của dữ liệu thật.", "Note: the illustrative image has a very bright studio background, so r<sub>glare</sub> is high; this is not a typical value for real data.")}</p>', "slate")
    # HSV / LAB
    hl = card(t("HSV 52 D và LAB 57 D", "HSV 52 D and LAB 57 D"),
              f'<div class="grid2" style="gap:14px"><div style="font-size:19px"><b class="c-teal">HSV</b> = 16 (H) + 16 (S) + 16 (V) + 4<br><span class="small muted">{t("4 số = mean H, mean S, mean V và trung bình của ba số đó.", "4 numbers = mean H, mean S, mean V and the average of those three.")}</span></div>'
              f'<div style="font-size:19px"><b class="c-blue">LAB</b> = 16 (L*) + 16 (a*) + 16 (b*) + 3×(mean, std, skewness) = 57<br><span class="small muted">{t("Skewness = độ lệch phân bố; L* tách độ sáng khỏi màu.", "Skewness = asymmetry of the distribution; L* keeps lightness apart from colour.")}</span></div></div>'
              f'<p class="small muted" style="margin-top:6px">{t("Histogram được chuẩn hóa và chỉ tính trên pixel không phải nền đen khi có mask hợp lệ.", "Histograms are normalised and, when a valid mask exists, computed on non-black foreground pixels only.")}</p>', "teal")
    foot = t("Code: <span class='mono'>features.extract_5patch_spatial_moments_45d</span>, <span class='mono'>extract_multigrid_chromatic_texture_50d</span>, <span class='mono'>extract_fast_all_branches</span> (q). ", "Code: <span class='mono'>features.extract_5patch_spatial_moments_45d</span>, <span class='mono'>extract_multigrid_chromatic_texture_50d</span>, <span class='mono'>extract_fast_all_branches</span> (q). ") + syn(lang)
    return page(lang, t("Hình F11 · Đặc trưng (4/4)", "Figure F11 · Features (4/4)"),
        t("Đặc trưng theo vị trí, màu-cạnh và chất lượng ảnh", "Position, colour-edge and image-quality features"),
        t("5-Patch, MGCT, vector chất lượng q, cùng cách đếm chiều của HSV/LAB.", "5-Patch, MGCT, the quality vector q, plus how HSV/LAB reach their dimensions."),
        f'<div class="grid2">{a}{b}</div><div style="height:16px"></div>{c}<div style="height:16px"></div>{hl}', foot)
FIGS.append(("F11", "spatial_quality_features", f11, False))
