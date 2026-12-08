"""Batch A - overview, scope, data audit and split protocol."""
from lib import *
import numpy as np
FIGS = []

# =============================================================== F01 hero pipeline
def f01(lang):
    t = t_factory(lang)
    t4, t6 = table(4), table(6)
    r65 = t4[t4.iloc[:, 1].round(2) == 0.65].iloc[0]
    routed = float(r65.iloc[3]); acc2 = float(r65.iloc[4]); acc1 = float(t4.iloc[0, 4])
    lat1 = float(t6.iloc[0, 5]); lat2 = float(t6.iloc[1, 5])
    def row(n, tone, title, desc, visuals, chip):
        return (f'<div class="card tone-{tone} flat" style="display:flex;gap:18px;align-items:center;padding:14px 18px">'
                f'<div style="flex:1 1 0;min-width:0"><div style="display:flex;gap:12px;align-items:center;margin-bottom:6px">{num(n, tone)}'
                f'<div style="font-size:25px;font-weight:800;color:var(--c);line-height:1.15">{title}</div></div>'
                f'<div style="font-size:19.5px">{desc}</div>'
                f'<div style="margin-top:8px">{pill(chip, tone)}</div></div>'
                f'<div style="display:flex;gap:10px;align-items:center;flex:none">{visuals}</div></div>')
    dn = arrow("down", "slate", 38)
    rows = []
    rows.append(row(1, "blue", t("Ảnh lá xoài đầu vào", "Mango-leaf image in"),
        t("Ảnh RGB từ camera/điện thoại, thường <b>320×240</b> hoặc <b>240×320</b> (MangoLeafBD). Có thể nhiễu, lóa, thiếu sáng.",
          "RGB photo from a camera/phone, typically <b>320×240</b> or <b>240×320</b> (MangoLeafBD). May be noisy, glared or dark."),
        imc("leaf_anth", "", 200, 150), "H × W × 3  (uint8)"))
    rows.append(row(2, "teal", t("Chuẩn hóa khung hình", "Standardize framing"),
        t("Cắt giữa <b>88%</b> rồi resize về <b>256×256</b> (INTER_AREA) để mọi ảnh cùng kích thước.",
          "Center-crop <b>88%</b>, then resize to <b>256×256</b> (INTER_AREA) so every image has the same size."),
        imc("leaf_std256", "", 150, 150), "256 × 256 × 3"))
    rows.append(row(3, "green", t("Tách lá + 3 cổng chất lượng", "Leaf ROI + 3 quality gates"),
        t("Tách lá bằng luật (Saturation + Chroma → Otsu → hình thái). Rồi <b>chỉ khi cần</b>: khử nhiễu (MAD), giảm lóa, phục hồi tương phản.",
          "Rule-based leaf mask (Saturation + Chroma → Otsu → morphology). Then <b>only when needed</b>: denoise (MAD), glare repair, contrast restore."),
        imc("seg_overlay", "", 150, 150) + arrow("right", "slate", 34) + imc("proc256", "", 150, 150), "256 × 256 × 3  + mask"))
    rows.append(row(4, "amber", t("7 nhánh đặc trưng thủ công", "7 handcrafted feature branches"),
        t("Thu về <b>128×128</b>, dùng chung một lần Sobel. Màu (HSV, LAB), kết cấu (LBP), vị trí (5-Patch), chất lượng (q), màu-cạnh (MGCT), hình dạng cạnh (HOG).",
          "Resize to <b>128×128</b>, share one Sobel pass. Colour (HSV, LAB), texture (LBP), position (5-Patch), quality (q), colour-edge (MGCT), edge shape (HOG)."),
        imc("lbp_map", "LBP", 120, 120) + imc("sobel_mag", t("Cạnh Sobel", "Sobel edges"), 120, 120), "52+57+28+45+7+50+1,764 = 2,003 D"))
    rows.append(row(5, "violet", t("Block-PCA: nén cân bằng", "Block-PCA: balanced compression"),
        t("Giữ nguyên <b>239</b> chiều màu/kết cấu/chất lượng; nén riêng HOG <b>1,764 → 64</b>; cân năng lượng (hệ số 0.45).",
          "Keep the <b>239</b> colour/texture/quality dims; compress HOG alone <b>1,764 → 64</b>; balance energy (factor 0.45)."),
        '<svg width="260" height="130" viewBox="0 0 260 130">' + srect(0, 10, 250, 34, "#c4b5fd", "#6d28d9", 8) + stext(125, 34, "2,003 D", 20, "#4c1d95", 800, "middle")
        + '<path d="M125 48 V70" stroke="#6d28d9" stroke-width="4"/><path d="M114 62 L125 74 L136 62" fill="none" stroke="#6d28d9" stroke-width="4"/>'
        + srect(0, 80, 190, 34, "#ddd6fe", "#6d28d9", 8) + stext(95, 104, "239 D", 19, "#4c1d95", 800, "middle")
        + srect(194, 80, 56, 34, "#a78bfa", "#6d28d9", 8) + stext(222, 104, "64", 19, "#fff", 800, "middle") + '</svg>', "2,003 → 303 D"))
    rows.append(row(6, "teal", t("Stage 1: Logistic Regression", "Stage 1: Logistic Regression"),
        t("Bộ phân loại tuyến tính nhanh cho <b>8 lớp</b>; chia logit cho nhiệt độ <b>T* = 0.758</b> để xác suất đáng tin hơn. Lấy xác suất lớn nhất = <b>confidence</b>.",
          "Fast linear classifier over <b>8 classes</b>; logits divided by temperature <b>T* = 0.758</b> for better-calibrated probabilities. Max probability = <b>confidence</b>."),
        '<svg width="260" height="130" viewBox="0 0 260 130">' + "".join(
            srect(0, 4 + i * 15, w, 11, "#0f766e" if i == 5 else "#99f6e4", "none", 3) for i, w in enumerate([22, 16, 12, 12, 18, 180, 22, 12]))
        + stext(190, 78, "Healthy 0.80", 19, "#0f766e", 800) + '</svg>', t("8 xác suất", "8 probabilities")))
    # gate row
    gate = (f'<div class="card tone-amber" style="padding:16px 20px"><div style="display:flex;gap:12px;align-items:center;margin-bottom:8px">{num(7, "amber")}'
            f'<div style="font-size:25px;font-weight:800;color:#b45309">{t("Cổng tin cậy τ = 0.65", "Confidence gate τ = 0.65")}</div>'
            f'<div style="margin-left:auto;font-size:19px" class="muted">{t("τ chọn trên tập Validation", "τ chosen on the Validation split")}</div></div>'
            f'<div class="grid2" style="gap:16px">'
            f'<div class="card tone-green" style="padding:12px 16px"><h4>{t("Confidence ≥ 0.65 → Đường nhanh", "Confidence ≥ 0.65 → Fast path")}</h4>'
            f'<p>{t("Nhận ngay nhãn Stage 1.", "Accept the Stage-1 label immediately.")} <b>{100-routed:.2f}%</b> {t("ảnh test", "of test images")}.</p>'
            f'<p class="small muted">{t("Độ trễ end-to-end", "End-to-end latency")} ≈ <b>{lat1:.2f} ms</b></p></div>'
            f'<div class="card tone-red" style="padding:12px 16px"><h4>{t("Confidence < 0.65 → Stage 2", "Confidence < 0.65 → Stage 2")}</h4>'
            f'<p>{t("Ensemble <b>SVM 0.55 + MLP 0.30 + kNN 0.15</b>, rồi <b>P = 0.30·P₁ + 0.70·P₂</b>.", "Ensemble <b>SVM 0.55 + MLP 0.30 + kNN 0.15</b>, then <b>P = 0.30·P₁ + 0.70·P₂</b>.")} <b>{routed:.2f}%</b> {t("ảnh test", "of test images")}.</p>'
            f'<p class="small muted">{t("Hai tầng trung bình", "Two-stage mean")} ≈ <b>{lat2:.2f} ms</b></p></div></div></div>')
    out = card(t("Kết quả: nhãn bệnh + confidence", "Output: disease label + confidence"),
        f'<div style="display:flex;gap:26px;align-items:center;flex-wrap:wrap"><div class="big">{acc2:.2f}%</div><div>{t("Accuracy in-domain (group-split, MangoLeafBD) ở τ = 0.65", "In-domain accuracy (group split, MangoLeafBD) at τ = 0.65")}'
        f'<br><span class="muted small">{t("Stage 1 một mình", "Stage 1 alone")}: {acc1:.2f}% · {t("Không phải độ chính xác ngoài vườn — xem Hình F17", "Not field accuracy — see Figure F17")}</span></div></div>', "violet", h="h4")
    body = '<div class="col" style="gap:8px">' + dn.join(rows) + dn + gate + dn + out + '</div>'
    foot = (f'{snap_label(lang)} — Table 4 (τ = 0.65), Table 6 (' + t("độ trễ", "latency") + f'). {syn(lang)}')
    return page(lang, t("Hình F01 · Tổng quan một ảnh đi qua hệ thống", "Figure F01 · One image through the system"),
        t("Pipeline: từ ảnh lá đến nhãn bệnh", "Pipeline: from a leaf photo to a disease label"),
        t("Mỗi bước nhận gì, tạo ra gì, và kích thước dữ liệu thay đổi ra sao.", "What each step takes in, what it produces, and how the data shape changes."), body, foot)
FIGS.append(("F01", "pipeline_one_image", f01, True))

# =============================================================== F02 scope map
def f02(lang):
    t = t_factory(lang)
    t6 = table(6); rss = float(t6.iloc[0, 9])
    rows = [
        (t("Phân loại ảnh (1 nhãn bệnh cho cả ảnh)", "Image classification (one disease label per image)"),
         t("Phát hiện đối tượng / vẽ khung bao quanh vết bệnh", "Object detection / boxes around lesions"), "blue"),
        (t("Tách lá bằng <b>luật xử lý ảnh</b> (Saturation + Chroma, Otsu, hình thái)", "Leaf mask by <b>image-processing rules</b> (Saturation + Chroma, Otsu, morphology)"),
         t("Mạng phân đoạn đã huấn luyện (U-Net…)", "A trained segmentation network (U-Net…)"), "teal"),
        (t("Đặc trưng <b>thủ công</b> + ML cổ điển (LR, SVM, MLP 1 lớp ẩn, kNN)", "<b>Handcrafted</b> features + classical ML (LR, SVM, 1-hidden-layer MLP, kNN)"),
         t("CNN / Transformer huấn luyện đầu-cuối", "An end-to-end CNN / Transformer"), "violet"),
        (t("Kết quả <b>in-domain</b> trên MangoLeafBD, chia theo nhóm specimen", "<b>In-domain</b> result on MangoLeafBD, split by specimen group"),
         t("Độ chính xác ngoài vườn thực tế", "Real-world field accuracy"), "green"),
        (t("<b>Zero-shot</b>: không dùng nhãn lẫn thống kê của MLDID. CORAL là <b>thích nghi không nhãn có dùng đặc trưng đích</b> (transductive)", "<b>Zero-shot</b>: no MLDID labels or statistics. CORAL is <b>unsupervised, transductive</b> adaptation (uses unlabeled target features)"),
         t("CORAL ≠ zero-shot thuần túy", "CORAL ≠ pure zero-shot"), "amber"),
        (t("Cổng confidence = <b>quy tắc định tuyến</b> (đường nhanh / Stage 2)", "Confidence gate = a <b>routing rule</b> (fast path / Stage 2)"),
         t("Bảo đảm đúng; phát hiện ảnh ngoài phân phối (open-set)", "A guarantee of correctness; open-set / out-of-distribution detection"), "red"),
        (t(f"Đo độ trễ CPU <b>một luồng</b>; tiến trình Python dùng ≈ <b>{rss:,.0f} MB RAM</b>", f"<b>Single-thread</b> CPU latency; the Python process uses ≈ <b>{rss:,.0f} MB RAM</b>"),
         t("Đã chạy trên điện thoại / vi điều khiển; “chỉ 480 KB RAM”", "Proven on a phone / microcontroller; “only 480 KB RAM”"), "slate"),
    ]
    hdr = (f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:10px"><div style="font-size:26px;font-weight:800;color:#15803d">✔ {t("Dự án LÀ", "The project IS")}</div>'
           f'<div style="font-size:26px;font-weight:800;color:#b91c1c">✘ {t("Dự án KHÔNG PHẢI", "The project is NOT")}</div></div>')
    body = hdr
    for yes, no, tone in rows:
        body += (f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:12px">'
                 f'<div class="card tone-green flat" style="padding:11px 16px;border-width:2.5px;--c:#15803d"><span class="ok">✔</span> {yes}</div>'
                 f'<div class="card tone-red flat" style="padding:11px 16px;--c:#b91c1c"><span class="no">✘</span> {no}</div></div>')
    body += note(t("<b>Mẹo vấn đáp:</b> luôn nói rõ <b>tập nào</b> (in-domain hay MLDID), <b>giao thức nào</b> (group-split, zero-shot, CORAL) trước khi nêu một con số.",
                   "<b>Defense tip:</b> always state <b>which dataset</b> (in-domain or MLDID) and <b>which protocol</b> (group split, zero-shot, CORAL) before quoting a number."), "info")
    foot = t("Nguồn thuật ngữ: README.md của learning-guide (“Important terminology policy”), docs/METHODOLOGY_AND_MATH.md; RAM lấy từ Table 6 (", "Terminology source: learning-guide README (“Important terminology policy”), docs/METHODOLOGY_AND_MATH.md; RAM from Table 6 (") + snapshot_name() + ").";
    return page(lang, t("Hình F02 · Phạm vi và cách dùng từ chính xác", "Figure F02 · Scope and precise wording"),
        t("Dự án này là gì — và không phải là gì", "What this project is — and is not"),
        t("Bảy cặp phát biểu giúp tránh nói quá khi thuyết minh.", "Seven statement pairs that help you avoid over-claiming."), body, foot)
def snapshot_name(): return SNAPSHOT["name"]
FIGS.append(("F02", "scope_is_and_is_not", f02, True))

# =============================================================== F03 pHash + HS walkthrough
def f03(lang):
    t = t_factory(lang)
    V = {v["k"]: v for v in META["variants"]}
    bits = META["phash"]["bits_a"]; med = META["phash"]["median"]; low = META["phash"]["low"]
    def bitgrid(b, cell=19, ref=None):
        s = svg_open(8 * cell + 4, 8 * cell + 4)
        for i, v in enumerate(b):
            y, x = divmod(i, 8)
            fill = "#0f172a" if v else "#ffffff"
            stroke = "#94a3b8"
            if ref is not None and ref[i] != v: stroke = "#dc2626"
            s += f'<rect x="{x*cell+2}" y="{y*cell+2}" width="{cell}" height="{cell}" fill="{fill}" stroke="{stroke}" stroke-width="{3 if (ref is not None and ref[i]!=v) else 1}"/>'
        return s + "</svg>"
    # step strip
    steps = [
        (t("Ảnh xám 32×32", "Gray 32×32"), im("ph_gray32_A", 150, 150, px=True), t("Bỏ màu, thu nhỏ còn 1,024 điểm ảnh.", "Drop colour, shrink to 1,024 pixels.")),
        (t("DCT → lấy khối 8×8", "DCT → keep 8×8 block"), im("ph_dct8", 150, 150, px=True), t("Phần tần số <b>thấp</b> = bố cục tổng thể (sáng = hệ số lớn).", "<b>Low</b>-frequency part = coarse layout (bright = large coefficient).")),
        (t(f"So với median = {med:.0f}", f"Compare with median = {med:.0f}"), "", t("Median của 7×7 = 49 hệ số (bỏ hàng 0 và cột 0). Hệ số &gt; median → bit 1.", "Median of the 7×7 = 49 coefficients (row 0 and column 0 excluded). Coefficient &gt; median → bit 1.")),
        (t("64 bit = “dấu vân tay”", "64 bits = “fingerprint”"), bitgrid(bits, 19), t("Đen = 1, trắng = 0.", "Black = 1, white = 0.")),
    ]
    strip = ""
    for i, (ti, vis, ds) in enumerate(steps):
        if i == 2:
            vis = ('<svg width="150" height="150" viewBox="0 0 150 150">' + srect(5, 5, 140, 140, "#fffbeb", "#b45309", 12)
                   + stext(75, 62, "coef", 20, "#78350f", 700, "middle") + stext(75, 92, "&gt;", 30, "#b45309", 800, "middle") + stext(75, 126, f"{med:.0f}", 30, "#b45309", 800, "middle") + "</svg>")
        strip += f'<div class="card tone-blue flat" style="padding:12px 12px 12px;text-align:center"><div style="font-weight:800;font-size:20px;color:#1e40af;margin-bottom:8px">{num(i+1)} {ti}</div><div style="display:flex;justify-content:center">{vis}</div><div class="small muted" style="margin-top:8px;line-height:1.3">{ds}</div></div>'
        if i < 3: strip += ""
    strip = f'<div class="grid4" style="gap:12px">{strip}</div>'
    # variants table
    names = {"A": t("Ảnh gốc", "Original"), "B": t("Sáng hơn + nén lại", "Brighter + re-compressed"), "C": t("Xoay 90°", "Rotated 90°"),
             "D": t("Zoom +6%", "Zoom +6%"), "E": t("Lá KHÁC (màu tương tự)", "DIFFERENT leaf (similar colours)")}
    rows = ""
    for k in "ABCDE":
        v = V[k]; ph = v["ham"] <= 6; hs = v["cos"] >= 0.992
        link = ph or hs
        if k == "A":
            cells = f'<td colspan="4" class="muted">{t("(tham chiếu)", "(reference)")}</td>'
        else:
            cells = (f'<td><b>{v["ham"]}</b> {"≤ 6 " if ph else "> 6 "}<span class="{"ok" if ph else "no"}">{"✔" if ph else "✘"}</span></td>'
                     f'<td><b>{v["cos"]:.4f}</b> <span class="{"ok" if hs else "no"}">{"✔" if hs else "✘"}</span></td>'
                     f'<td><span class="{"ok" if link else "no"}">{t("NỐI", "LINK") if link else t("không nối", "no link")}</span></td>'
                     f'<td>{t("Sai! (khác lá)", "Wrong! (other leaf)") if k=="E" and link else ""}</td>')
        rows += f'<tr><td style="width:150px">{im("var_"+k, 130, 98)}</td><td style="font-weight:700">{k}. {names[k]}</td>{cells}</tr>'
    tbl = (f'<table class="tbl"><tr><th></th><th>{t("Biến thể so với A", "Variant vs A")}</th><th>{t("pHash: Hamming", "pHash: Hamming")}</th><th>{t("HSV: cosine ≥ 0.992", "HSV: cosine ≥ 0.992")}</th><th>{t("Quy tắc OR", "OR rule")}</th><th></th></tr>{rows}</table>')
    hs_row = (f'<div class="grid3" style="margin-top:14px;gap:14px">' +
              "".join(f'<div class="imc">{im("crop60_"+k, 150, 112)}<div style="height:6px"></div>{im("hs_"+k, 176, 118, px=True)}<div class="cap"><b>{k}</b> · {t("lưới Hue×Saturation 12×8", "Hue×Saturation grid 12×8")}</div></div>' for k in "ABE") + "</div>")
    s1 = card(t("A · pHash: “bố cục thô” của ảnh", "A · pHash: the image’s “coarse layout”"),
              strip + eq(t("d<sub>H</sub>(hashA, hashB) = số bit khác nhau &nbsp;→&nbsp; nối nếu d<sub>H</sub> ≤ 6 (trong 64)", "d<sub>H</sub>(hashA, hashB) = number of differing bits &nbsp;→&nbsp; link if d<sub>H</sub> ≤ 6 (out of 64)"), "blue"), "blue")
    s2 = card(t("B · Histogram màu HSV: “bảng màu” vùng giữa", "B · HSV colour histogram: the centre “palette”"),
              f'<div style="display:flex;gap:22px;align-items:center"><div style="flex:1">{t("Cắt <b>60% ở giữa</b> → 64×64 → HSV → histogram Hue×Saturation <b>12×8 = 96 ô</b> → chuẩn hóa L2 → so bằng cosine.", "Crop the <b>central 60%</b> → 64×64 → HSV → Hue×Saturation histogram <b>12×8 = 96 bins</b> → L2-normalize → compare by cosine.")}'
              + eq("cos(h<sub>A</sub>, h<sub>B</sub>) = h<sub>A</sub>·h<sub>B</sub> ≥ 0.992", "teal") + f'</div>{hs_row.replace("margin-top:14px;","")}</div>', "teal")
    s3 = card(t("C · Vì sao dùng cả hai (OR) — kết quả thật của code repo trên lá minh họa", "C · Why both (OR) — real repo-code results on the illustrative leaf"), tbl, "violet")
    s4 = note(t("<b>Đọc kết quả:</b> B: pHash bắt được nhưng màu đổi nên HSV trượt · C: xoay 90° làm pHash trượt nhưng HSV bắt được → phải dùng <b>OR</b>. "
                "<b>Hạn chế:</b> E là lá khác nhưng phân bố màu gần giống nên HSV vẫn nối (nối nhầm). Điều này làm nhóm <i>gộp nhiều hơn</i> — an toàn cho chống rò rỉ nhưng làm các fold lệch kích thước.",
                "<b>Reading it:</b> B: pHash catches it but the colours changed so HSV misses · C: a 90° rotation breaks pHash but HSV catches it → hence <b>OR</b>. "
                "<b>Limitation:</b> E is a different leaf with similar colour distribution and HSV still links it (false link). That merges <i>more</i> than necessary — safe for leakage control but makes fold sizes uneven."), "warn")
    foot = t("Thuật toán: <span class='mono'>audit.compute_phash_and_hsv_signature</span> (ngưỡng trong <span class='mono'>build_audited_manifest</span>: Hamming ≤ 6 OR cosine ≥ 0.992). ", "Algorithm: <span class='mono'>audit.compute_phash_and_hsv_signature</span> (thresholds in <span class='mono'>build_audited_manifest</span>: Hamming ≤ 6 OR cosine ≥ 0.992). ") + syn(lang)
    return page(lang, t("Hình F03 · Kiểm toán dữ liệu (1/3)", "Figure F03 · Data audit (1/3)"),
        t("Làm sao máy nhận ra “cùng một chiếc lá”: pHash + HSV", "How the machine spots “the same leaf”: pHash + HSV"),
        t("Hai phép đo bổ sung nhau; chỉ cần một trong hai đạt ngưỡng là hai ảnh được nối.", "Two complementary measures; if either passes its threshold, the two images are linked."),
        s1 + '<div style="height:16px"></div>' + s2 + '<div style="height:16px"></div>' + s3 + '<div style="height:14px"></div>' + s4, foot)
FIGS.append(("F03", "phash_hsv_same_leaf", f03, False))

# =============================================================== F04 graph clustering
def f04(lang):
    t = t_factory(lang)
    t1 = table(1)
    names = list(t1.iloc[:, 1]); imgs = [int(x) for x in t1.iloc[:, 2]]; cl = [int(x) for x in t1.iloc[:, 3]]; dup = [float(x) for x in t1.iloc[:, 4]]
    # graph svg
    W, H = 520, 330
    nodes = {"A": (70, 90), "B": (190, 40), "C": (300, 110), "D": (420, 60), "E": (110, 250), "F": (250, 275), "G": (440, 250)}
    edges = [("A", "B", "P"), ("B", "C", "H"), ("C", "D", "P"), ("E", "F", "H")]
    gcol = {"A": "#2563eb", "B": "#2563eb", "C": "#2563eb", "D": "#2563eb", "E": "#15803d", "F": "#15803d", "G": "#b45309"}
    s = svg_open(W, H)
    for a, b, k in edges:
        (x1, y1), (x2, y2) = nodes[a], nodes[b]
        s += sline(x1, y1, x2, y2, "#64748b", 4)
        s += srect((x1 + x2) / 2 - 17, (y1 + y2) / 2 - 15, 34, 28, "#fff", "#64748b", 8, 2) + stext((x1 + x2) / 2, (y1 + y2) / 2 + 7, k, 20, "#334155", 800, "middle")
    for n, (x, y) in nodes.items():
        s += f'<circle cx="{x}" cy="{y}" r="30" fill="{gcol[n]}" stroke="#fff" stroke-width="4"/>' + stext(x, y + 8, n, 24, "#fff", 800, "middle")
    s += srect(215, 168, 290, 38, "#eff6ff", "#2563eb", 8) + stext(360, 194, t("A và D: không nối trực tiếp", "A and D: no direct edge"), 17, "#1e40af", 700, "middle")
    s += "</svg>"
    steps = [
        (t("Bắt đầu từ node chưa thăm: <b>A</b>", "Start from an unvisited node: <b>A</b>"), "stack: [A]"),
        (t("Duyệt hàng xóm của A → <b>B</b>", "Visit A’s neighbour → <b>B</b>"), "stack: [B]"),
        (t("B → <b>C</b> → <b>D</b> (đi theo chuỗi cạnh)", "B → <b>C</b> → <b>D</b> (follow the chain of edges)"), "stack: [C] → [D]"),
        (t("Hết hàng xóm → <b>{A,B,C,D} = group 0</b>", "No more neighbours → <b>{A,B,C,D} = group 0</b>"), t("stack rỗng", "stack empty")),
        (t("Node chưa thăm kế tiếp: E → F ⇒ <b>group 1</b>; G ⇒ <b>group 2</b>", "Next unvisited: E → F ⇒ <b>group 1</b>; G ⇒ <b>group 2</b>"), ""),
    ]
    st = "".join(f'<div style="display:flex;gap:10px;align-items:flex-start;margin:7px 0">{num(i+1,"violet")}<div style="flex:1">{a}<div class="mono small muted">{b}</div></div></div>' for i, (a, b) in enumerate(steps))
    left = card(t("Đồ thị minh họa (giả lập)", "Illustrative graph (toy)"), s + f'<div class="small muted">P = {t("thỏa pHash", "pHash passes")} · H = {t("thỏa HSV", "HSV passes")}</div>', "blue") 
    right = card(t("Connected components bằng DFS/stack", "Connected components via DFS/stack"), st +
                 eq(t("Nối bắc cầu: A~B, B~C, C~D ⇒ A,D cùng group", "Transitive: A~B, B~C, C~D ⇒ A,D same group"), "violet"), "violet")
    # bar chart real
    bw, bh = 520, 24 + 8 * 38
    c = svg_open(bw + 150, bh + 6)
    c += stext(0, 20, t("Ảnh trong lớp = 500 (thanh xám)", "Images per class = 500 (grey bar)"), 17, "#475569", 700)
    for i, (n, k, d) in enumerate(zip(names, cl, dup)):
        y = 38 + i * 38
        c += stext(0, y + 20, n.replace("_", " "), 17, "#0f172a", 700)
        c += srect(160, y, 360, 26, "#e2e8f0", "none", 5) + srect(160, y, 360 * k / 500, 26, "#2563eb" if k > 150 else "#dc2626", "none", 5)
        c += (stext(166, y + 20, f"{k}", 17, "#fff", 800) if k >= 60 else stext(166 + 360 * k / 500 + 8, y + 20, f"{k}", 17, "#7f1d1d", 800))
        c += stext(530, y + 20, f"{d:.1f}%", 17, "#b91c1c" if d > 40 else "#475569", 800)
    c += stext(530, 20, t("% trùng", "% dup"), 16, "#475569", 700)
    c += "</svg>"
    chart = card(t("Dữ liệu thật (Table 1): 500 ảnh ≠ 500 mẫu vật", "Real data (Table 1): 500 images ≠ 500 specimens"), c +
                 f'<p class="small">{t("Thanh xanh/đỏ = số <b>nhóm specimen độc lập</b>. Tổng: <b>2,554</b> nhóm từ <b>4,000</b> ảnh.", "Blue/red bar = number of <b>independent specimen groups</b>. Total: <b>2,554</b> groups from <b>4,000</b> images.")}</p>', "red")
    lim = note(t("<b>Hai điều cần nhớ:</b> (1) đồ thị được dựng <b>riêng cho từng lớp bệnh</b> — không phát hiện trùng lặp xuyên nhãn; (2) liên kết bắc cầu có thể gộp những nhóm rất lớn (Cutting Weevil chỉ còn 31 nhóm) → an toàn cho chống rò rỉ nhưng làm các fold lệch kích thước.",
                "<b>Two things to remember:</b> (1) the graph is built <b>per disease class</b> — no cross-label duplicate detection; (2) transitive links can create very large groups (Cutting Weevil collapses to 31 groups) → safe against leakage but makes fold sizes uneven."), "warn")
    foot = t("Thuật toán: <span class='mono'>audit.build_audited_manifest</span> (adjacency = Hamming ≤ 6 OR cosine ≥ 0.992). Số liệu thanh: ", "Algorithm: <span class='mono'>audit.build_audited_manifest</span> (adjacency = Hamming ≤ 6 OR cosine ≥ 0.992). Bar data: ") + "Table 1 (" + SNAPSHOT["name"] + "). " + t("Đồ thị trái là ví dụ giả lập.", "The left graph is a toy example.")
    return page(lang, t("Hình F04 · Kiểm toán dữ liệu (2/3)", "Figure F04 · Data audit (2/3)"),
        t("Từ từng cặp ảnh tới “nhóm mẫu vật” (specimen group)", "From image pairs to “specimen groups”"),
        t("Mỗi ảnh là một node; hai ảnh giống nhau được nối; mỗi thành phần liên thông là một nhóm.", "Each image is a node; similar images are linked; each connected component is a group."),
        f'<div class="grid2">{left}{right}</div><div style="height:16px"></div>{chart}<div style="height:14px"></div>{lim}', foot)
FIGS.append(("F04", "specimen_graph_groups", f04, True))

# =============================================================== F05 split protocol
def f05(lang):
    t = t_factory(lang)
    import pandas as pd
    gc = {"G1": "#2563eb", "G2": "#15803d", "G3": "#b45309", "G4": "#6d28d9"}
    def chip(g, i, leak=False):
        ring = "box-shadow:0 0 0 4px #dc2626;" if leak else ""
        return f'<span style="display:inline-flex;align-items:center;justify-content:center;width:46px;height:46px;border-radius:10px;background:{gc[g]};color:#fff;font-weight:800;font-size:17px;margin:4px;{ring}">{g[1]}{"abcd"[i]}</span>'
    rand_train = [("G1", 0), ("G1", 1), ("G1", 2), ("G2", 0), ("G2", 1), ("G3", 0), ("G3", 1), ("G3", 2)]
    rand_test = [("G1", 3), ("G2", 2), ("G4", 0), ("G4", 1)]
    leak = {"G1", "G2"}
    grp_train = [("G1", 0), ("G1", 1), ("G1", 2), ("G1", 3), ("G3", 0), ("G3", 1), ("G3", 2)]
    grp_test = [("G2", 0), ("G2", 1), ("G2", 2), ("G4", 0), ("G4", 1)]
    A = card(t("Random split theo file ảnh", "Random split by image file"),
             f'<div class="small muted">TRAIN</div><div>{"".join(chip(g,i) for g,i in rand_train)}</div><div class="small muted" style="margin-top:6px">TEST</div><div>{"".join(chip(g,i,g in leak) for g,i in rand_test)}</div>'
             f'<p class="no" style="margin-top:8px">{t("Nhóm G1, G2 có ảnh ở cả Train và Test → rò rỉ", "Groups G1, G2 appear in both Train and Test → leakage")}</p>', "red", badge="39.0 %")
    B = card(t("Group split theo specimen", "Group split by specimen"),
             f'<div class="small muted">TRAIN</div><div>{"".join(chip(g,i) for g,i in grp_train)}</div><div class="small muted" style="margin-top:6px">TEST</div><div>{"".join(chip(g,i) for g,i in grp_test)}</div>'
             f'<p class="ok" style="margin-top:8px">{t("Mỗi nhóm chỉ nằm trong một tập → 0% rò rỉ", "Each group lives in exactly one split → 0% leakage")}</p>', "green", badge="0.0 %")
    top = f'<div class="grid2">{A}{B}</div><p class="small muted" style="margin:6px 4px 0">{t("Ví dụ giả lập: 12 ảnh, 4 nhóm. Chữ trong ô = nhóm + thứ tự ảnh. Con số 39.0% / 0.0% là kết quả đo thật ở Table 1.", "Toy example: 12 images, 4 groups. Tile text = group + image index. 39.0% / 0.0% are the real measurements from Table 1.")}</p>'
    # real fold sizes from the manifest
    folds = [("Fold 0", 717, "Test", "#b91c1c"), ("Fold 1", 1334, "Val", "#b45309"), ("Fold 2", 667, "Train", "#2563eb"), ("Fold 3", 555, "Train", "#2563eb"), ("Fold 4", 727, "Train", "#2563eb")]
    tot = sum(f[1] for f in folds)
    fb = '<div style="display:flex;gap:6px;margin-top:6px">' + "".join(
        f'<div style="flex:{n};background:{c};color:#fff;border-radius:10px;padding:10px 6px;text-align:center;min-width:0"><div style="font-weight:800;font-size:19px">{f}</div><div style="font-size:24px;font-weight:800">{n:,}</div><div style="font-size:17px;font-weight:700">{r}</div></div>'
        for f, n, r, c in folds) + "</div>"
    C = card(t("StratifiedGroupKFold (5 fold) → Train / Val / Test", "StratifiedGroupKFold (5 folds) → Train / Val / Test"),
             fb + f'<p class="small" style="margin-top:8px">{t("Fold 0 → <b>Test_Orig</b> (717) · Fold 1 → <b>Val_Orig</b> (1,334) · Folds 2–4 → <b>Train_Orig</b> (1,949). <b>Stratified</b> = giữ cân bằng lớp; <b>Group</b> = không tách một nhóm.", "Fold 0 → <b>Test_Orig</b> (717) · Fold 1 → <b>Val_Orig</b> (1,334) · Folds 2–4 → <b>Train_Orig</b> (1,949). <b>Stratified</b> = keep classes balanced; <b>Group</b> = never split a group.")}'
             f' {t("Kích thước fold lệch vì có nhóm rất lớn.", "Fold sizes are uneven because some groups are huge.")}</p>', "blue")
    # who is fit on what
    rows = [
        (t("StandardScaler, PCA(HOG→64), hệ số α", "StandardScaler, PCA(HOG→64), scale α"), "fit", "transform", "transform"),
        (t("Trọng số Logistic Regression", "Logistic Regression weights"), "fit", "—", "—"),
        (t("Siêu tham số C (chọn theo Macro-F1)", "Hyper-parameter C (picked by Macro-F1)"), "—", "chọn" if lang == "vi" else "pick", "—"),
        (t("Nhiệt độ T* (cực tiểu NLL)", "Temperature T* (minimise NLL)"), "—", "fit", "—"),
        (t("Ngưỡng cổng τ", "Gate threshold τ"), "—", t("chọn", "pick"), "—"),
        (t("Báo cáo Accuracy / Macro-F1 cuối", "Final Accuracy / Macro-F1 report"), "—", "—", t("đo 1 lần", "measure once")),
    ]
    def cellc(v):
        if v in ("fit",): return f'<td><span class="pill solid tone-blue">fit</span></td>' if False else f'<td><span class="tone-blue"><span class="pill solid">fit</span></span></td>'
        if v == "transform": return f'<td><span class="tone-slate"><span class="pill">transform</span></span></td>'
        if v in ("chọn", "pick"): return f'<td><span class="tone-amber"><span class="pill solid">{v}</span></span></td>'
        if v in ("đo 1 lần", "measure once"): return f'<td><span class="tone-red"><span class="pill solid">{v}</span></span></td>'
        return f'<td class="muted">—</td>'
    tb = f'<table class="tbl"><tr><th>{t("Thành phần", "Component")}</th><th>Train</th><th>Validation</th><th>Test</th></tr>' + "".join(f'<tr><td>{a}</td>{cellc(b)}{cellc(c)}{cellc(d)}</tr>' for a, b, c, d in rows) + "</table>"
    D = card(t("Ai được “học” từ tập nào?", "Who learns from which split?"), tb + f'<p class="small muted" style="margin-top:8px">{t("Test không bao giờ được dùng để fit hay chọn tham số; Validation dùng để chọn C, T*, τ.", "Test is never used to fit or tune anything; Validation chooses C, T*, τ.")}</p>', "violet")
    foot = t("Kích thước fold: results/manifests/manifest_MANGO_audited.csv (cột <span class='mono'>fold_id</span>, <span class='mono'>split_group</span>). Quy trình: <span class='mono'>audit.build_audited_manifest</span>, <span class='mono'>models.CalibratedConfidenceGatedSystem.fit_and_calibrate</span>. 39.0% / 0.0%: Table 1.",
             "Fold sizes: results/manifests/manifest_MANGO_audited.csv (<span class='mono'>fold_id</span>, <span class='mono'>split_group</span> columns). Procedure: <span class='mono'>audit.build_audited_manifest</span>, <span class='mono'>models.CalibratedConfidenceGatedSystem.fit_and_calibrate</span>. 39.0% / 0.0%: Table 1.")
    return page(lang, t("Hình F05 · Kiểm toán dữ liệu (3/3)", "Figure F05 · Data audit (3/3)"),
        t("Chia dữ liệu đúng: theo nhóm specimen, không theo từng file", "Splitting correctly: by specimen group, not by file"),
        t("Vì sao accuracy cao có thể “ảo”, và quy trình nào giữ cho phép đo trung thực.", "Why a high accuracy can be misleading, and which protocol keeps the measurement honest."),
        top + '<div style="height:16px"></div>' + C + '<div style="height:16px"></div>' + D, foot)
FIGS.append(("F05", "split_protocol_group_kfold", f05, False))
