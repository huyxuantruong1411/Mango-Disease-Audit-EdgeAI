"""Batch D - external validity, edge trade-off, evidence map, code map."""
from lib import *
import numpy as np, math, re
from figs_b import overlay
FIGS = []

# =============================================================== F16 canonical pose
def f16(lang):
    t = t_factory(lang)
    P = META["pose"]
    tips = {"0": "left", "35": "left", "80": "right"}
    def axis_overlay(a):
        mu = P[a]["mu"]; v = P[a]["vec"]
        x1, y1 = mu[0] - v[0] * 95, mu[1] - v[1] * 95; x2, y2 = mu[0] + v[0] * 95, mu[1] + v[1] * 95
        nx, ny = -v[1], v[0]
        ax, ay = x2 - v[0] * 22, y2 - v[1] * 22
        head = f"{x2:.1f},{y2:.1f} {ax+nx*11:.1f},{ay+ny*11:.1f} {ax-nx*11:.1f},{ay-ny*11:.1f}"
        return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="#ef4444" stroke-width="5"/><polygon points="{head}" fill="#ef4444"/>'
                f'<circle cx="{mu[0]:.1f}" cy="{mu[1]:.1f}" r="8" fill="#facc15" stroke="#7c2d12" stroke-width="2.5"/>')
    rows = ""
    for a in ["0", "35", "80"]:
        th = P[a]["angle"]
        tip = t("đầu nhọn nằm bên TRÁI", "pointed end ends up on the LEFT") if tips[a] == "left" else t("đầu nhọn nằm bên PHẢI", "pointed end ends up on the RIGHT")
        rows += (f'<div class="row" style="align-items:center;gap:12px;margin-bottom:10px">'
                 f'<div class="imc">{im("pose_in_"+a, 190, 190)}<div class="cap">{t("Lá chụp ở góc", "Leaf photographed at")} ~{a}°</div></div>{arrow("right","slate",30)}'
                 f'<div class="imc">{overlay("pose_mask_"+a, 190, axis_overlay(a), vb=256)}<div class="cap">{t("Trục chính (đỏ), tâm (vàng)", "Principal axis (red), centroid (yellow)")}<br><b>θ = {th:.0f}°</b></div></div>{arrow("right","slate",30)}'
                 f'<div class="imc">{im("pose_out_"+a, 190, 190)}<div class="cap">{t("Sau chuẩn hóa — ", "After normalisation — ")}<b>{tip}</b></div></div></div>')
    pa = card(t("Kết quả thật của code trên lá minh họa xoay ở 3 góc", "Real code output on an illustrative leaf rotated to 3 angles"), rows, "blue")
    cov = np.array(P["35"]["cov"]); ev = sorted(P["35"]["eig"], reverse=True); vec = P["35"]["vec"]; mu = P["35"]["mu"]
    steps = [
        (t("Tách lá → toạ độ các pixel foreground", "Segment the leaf → coordinates of foreground pixels"), ""),
        (t("Tâm μ và ma trận hiệp phương sai Σ", "Centroid μ and covariance matrix Σ"), f"μ = ({mu[0]:.0f}, {mu[1]:.0f}) &nbsp; Σ = [[{cov[0,0]:.0f}, {cov[0,1]:.0f}], [{cov[1,0]:.0f}, {cov[1,1]:.0f}]]"),
        (t("Vector riêng của trị riêng lớn nhất = trục dài của lá", "Eigenvector of the largest eigenvalue = the leaf’s long axis"), f"λ = ({ev[0]:.0f}, {ev[1]:.0f}) &nbsp; v = ({vec[0]:.2f}, {vec[1]:.2f})"),
        (t("Góc θ = atan2(v<sub>y</sub>, v<sub>x</sub>); xoay ảnh quanh tâm", "Angle θ = atan2(v<sub>y</sub>, v<sub>x</sub>); rotate around the centroid"), f"θ = {P['35']['angle']:.0f}°"),
        (t("Cắt sát lá (lề 2.5%), đặt vào khung 256×256 giữ tỷ lệ", "Tight crop (2.5% margin), letterbox into 256×256 keeping aspect"), ""),
        (t("Chuẩn hóa độ sáng L* của foreground (LAB)", "Foreground L* constancy (LAB)"), ""),
        (t("Chạy cổng chất lượng rồi trích đặc trưng như bình thường", "Run the quality gates, then extract features as usual"), ""),
    ]
    st = "".join(f'<div style="display:flex;gap:10px;align-items:flex-start;margin:7px 0">{num(i+1,"violet")}<div style="flex:1">{a}' + (f'<div class="mono small muted">{b}</div>' if b else "") + '</div></div>' for i, (a, b) in enumerate(steps))
    pb = card(t("7 bước của canonicalize_leaf_organ_image (số liệu thật của lá 35°)", "The 7 steps of canonicalize_leaf_organ_image (real numbers for the 35° leaf)"), st, "violet")
    pc = card(t("Điều cần để ý: trục PCA không có “chiều”", "Watch out: a PCA axis has no “direction”"),
              f'<p style="margin:0 0 8px">{t("Vector riêng v và −v cùng mô tả một trục. Vì vậy sau khi xoay, lá có thể nằm <b>đầu nhọn bên trái</b> hoặc <b>bên phải</b> (xem hàng 1–2 so với hàng 3 ở trên).", "Eigenvectors v and −v describe the same axis. So after rotation the leaf may end up <b>tip-left</b> or <b>tip-right</b> (compare rows 1–2 with row 3 above).")}</p>'
              f'<p style="margin:0">{t("Các đặc trưng phụ thuộc vị trí (5-Patch, MGCT) có thể thay đổi theo lật 180°. Đây là điểm nên kiểm tra trên ảnh thật trước khi khẳng định.", "Position-dependent features (5-Patch, MGCT) can change under a 180° flip. This is worth verifying on real images before making a claim.")}</p>', "amber")
    foot = t("Code: <span class='mono'>preprocessing.canonicalize_leaf_organ_image</span> (color_mode = lab_l). Hướng đầu nhọn đo bằng độ rộng mask ở hai đầu ảnh kết quả. ", "Code: <span class='mono'>preprocessing.canonicalize_leaf_organ_image</span> (color_mode = lab_l). Tip side measured from the mask width at both ends of the output. ") + syn(lang)
    return page(lang, t("Hình F16 · Khái quát hóa ngoài miền (1/2)", "Figure F16 · External generalisation (1/2)"),
        t("Canonical Leaf Pose: xoay trục dài của lá về nằm ngang", "Canonical Leaf Pose: rotate the leaf’s long axis to horizontal"),
        t("Dùng PCA trên toạ độ pixel của lá để chuẩn hóa tư thế trước khi trích đặc trưng.", "Use PCA on the leaf’s pixel coordinates to normalise pose before feature extraction."),
        pa + '<div style="height:16px"></div>' + f'<div class="grid2" style="align-items:start">{pb}{pc}</div>', foot)
FIGS.append(("F16", "canonical_pose_pca", f16, False))

# =============================================================== F17 domain shift + CORAL
def f17(lang):
    t = t_factory(lang)
    t7 = table(7)
    labels = [t("Nội miền, ảnh gốc\n(MangoLeafBD, 5 lớp)", "In-domain, source view\n(MangoLeafBD, 5 classes)"), t("MLDID zero-shot\nảnh gốc", "MLDID zero-shot\nsource view"),
              t("Nội miền, canonical\n(5 lớp)", "In-domain, canonical\n(5 classes)"), t("MLDID zero-shot\ncanonical pose", "MLDID zero-shot\ncanonical pose"), t("MLDID canonical\n+ CORAL", "MLDID canonical\n+ CORAL")]
    cols = ["#15803d", "#b91c1c", "#16a34a", "#2563eb", "#b45309"]
    accs = [float(x) for x in t7.iloc[:, 4]]; f1s = [float(x) for x in t7.iloc[:, 6]]
    W, H = 1030, 330; x0 = 60
    cs = svg_open(W, H + 150)
    for v in [0, 20, 40, 60, 80, 100]:
        y = 40 + (100 - v) / 100 * H
        cs += sline(x0, y, W, y, "#e2e8f0", 1.5) + stext(x0 - 10, y + 6, str(v), 16, "#64748b", 600, "end")
    yc = 40 + 0.8 * H
    cs += sline(x0, yc, W, yc, "#dc2626", 3, "9 6") + sline(300, H + 128, 350, H + 128, "#dc2626", 3, "9 6") + stext(360, H + 134, t("ngẫu nhiên = 20% (chỉ có 5 lớp chung)", "chance = 20% (only 5 shared classes)"), 18, "#b91c1c", 800)
    slot = (W - x0) / 5
    for i, (a, f, c, lb) in enumerate(zip(accs, f1s, cols, labels)):
        x = x0 + i * slot + 30; h = a / 100 * H; bw = slot - 60
        cs += srect(x, 40 + H - h, bw, h, c, "none", 8) + stext(x + bw / 2, 40 + H - h - 10, f"{a:.2f}%", 22, c, 800, "middle")
        cs += stext(x + bw / 2, 40 + H - h + 26, f"F1 = {f:.3f}", 16, "#fff", 700, "middle")
        for k, line in enumerate(lb.split("\n")): cs += stext(x + bw / 2, H + 68 + k * 22, line, 16.5, "#0f172a", 700, "middle")
    cs += "</svg>"
    pa = card(t("Kết quả Table 7: một con số cần đi kèm giao thức của nó", "Table 7: a number must travel with its protocol"), cs +
              f'<p class="small muted">{t("Đây là các số <b>5 lớp chung</b> (không phải 8 lớp như Table 3–4). 99.34% là accuracy 5 lớp trên MangoLeafBD (N = 455); các cột MLDID dùng N = 3,000 ảnh ngoài.", "These are <b>5-shared-class</b> numbers (not the 8-class ones of Tables 3–4). 99.34% is 5-class accuracy on MangoLeafBD (N = 455); the MLDID bars use N = 3,000 external images.")}</p>', "blue")
    # taxonomy
    def trow(name, tone, lab, stat, feat, desc):
        yn = lambda b: f'<span class="{"no" if b else "ok"}">{t("Có", "Yes") if b else t("Không", "No")}</span>'
        return f'<tr><td><span class="tone-{tone}"><span class="pill solid">{name}</span></span></td><td style="text-align:center">{yn(lab)}</td><td style="text-align:center">{yn(stat)}</td><td style="text-align:center">{yn(feat)}</td><td class="small">{desc}</td></tr>'
    tb = (f'<table class="tbl"><tr><th>{t("Giao thức", "Protocol")}</th><th style="text-align:center">{t("Dùng nhãn đích?", "Target labels?")}</th><th style="text-align:center">{t("Dùng thống kê đích?", "Target statistics?")}</th><th style="text-align:center">{t("Dùng đặc trưng đích?", "Target features?")}</th><th>{t("Gọi đúng tên", "Correct name")}</th></tr>'
          + trow("zero-shot", "red", False, False, False, t("Mô hình nguồn áp thẳng lên đích", "Source model applied directly to the target"))
          + trow("canonical pose", "blue", False, False, False, t("Vẫn zero-shot: chỉ chuẩn hóa hình học/độ sáng từng ảnh", "Still zero-shot: only per-image geometry/brightness normalisation"))
          + trow("CORAL", "amber", False, True, True, t("<b>Thích nghi không giám sát, transductive</b> — không phải zero-shot thuần", "<b>Unsupervised, transductive adaptation</b> — not pure zero-shot")) + "</table>")
    pb = card(t("Gọi tên đúng từng thí nghiệm", "Name each experiment correctly"), tb, "slate")
    # coral toy
    rng = np.random.default_rng(2)
    Cs = np.array([[2.4, 1.1], [1.1, 1.0]]); Ct = np.array([[1.0, -0.7], [-0.7, 2.6]])
    def ell(C, cx, cy, sc, col, dash=None, sw=4, fill="none"):
        w, v = np.linalg.eigh(C); th = np.linspace(0, 2 * np.pi, 80)
        pts = (v @ np.diag(np.sqrt(w)) @ np.vstack([np.cos(th), np.sin(th)])) * sc
        d = " ".join(f"{cx+x:.1f},{cy-y:.1f}" for x, y in pts.T)
        return f'<polygon points="{d}" fill="{fill}" stroke="{col}" stroke-width="{sw}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"
    def panel(title, shapes):
        return f'<div class="imc"><div style="font-weight:800;font-size:19px;margin-bottom:4px">{title}</div>' + svg_open(250, 200) + srect(2, 2, 246, 196, "#fff", "#cbd5e1", 8) + shapes + "</svg></div>"
    before = ell(Cs, 125, 100, 46, "#2563eb", None, 4, "rgba(37,99,235,.12)") + ell(Ct, 125, 100, 46, "#ea580c", None, 4, "rgba(234,88,12,.12)")
    after = ell(Ct, 125, 100, 46, "#ea580c", None, 4, "rgba(234,88,12,.12)") + ell(Ct, 125, 100, 46, "#2563eb", "8 5", 3)
    pc = card(t("CORAL trực giác: căn hình dạng “đám mây” đặc trưng", "CORAL intuition: align the shape of the feature “cloud”"),
              f'<div class="row" style="gap:24px;align-items:center"><div class="row" style="gap:12px;align-items:center;flex:none">{panel(t("Trước", "Before"), before)}{arrow("right","slate",34)}{panel(t("Sau", "After"), after)}</div>'
              f'<div style="flex:1"><div style="font-size:18.5px"><span class="c-blue"><b>■</b></span> {t("nguồn", "source")} &nbsp; <span style="color:#ea580c"><b>■</b></span> {t("đích", "target")}</div>'
              + eq("Z′ = Z<sub>s</sub> · C<sub>s</sub><sup>−1/2</sup> · C<sub>t</sub><sup>1/2</sup>", "amber") +
              f'<p class="small muted" style="margin:6px 0 0">{t("C = ma trận hiệp phương sai của đặc trưng. Cần đặc trưng <b>không nhãn</b> của miền đích → transductive. Repo còn thêm quantile matching và căn theo khối.", "C = covariance matrix of the features. Needs <b>unlabelled</b> target features → transductive. The repo also adds quantile matching and block-wise alignment.")}</p></div></div>', "amber")
    nt = note(t("<b>Kết luận trung thực:</b> chuẩn hóa pose cải thiện zero-shot nhưng vẫn thấp xa nội miền; CORAL ở đây <b>không</b> giúp (thấp hơn canonical). Không nên nói đã giải quyết khái quát hóa ngoài vườn.", "<b>Honest conclusion:</b> pose normalisation improves zero-shot but stays far below in-domain; CORAL does <b>not</b> help here (lower than canonical). Do not claim field generalisation is solved."), "bad")
    foot = t("Số liệu: Table 7 (", "Data: Table 7 (") + SNAPSHOT["name"] + t("). Ellipse CORAL là ví dụ 2-D giả lập. Code: <span class='mono'>models.coral_align_features</span>, <span class='mono'>evaluation</span> (mục 14).", "). The CORAL ellipses are a toy 2-D example. Code: <span class='mono'>models.coral_align_features</span>, <span class='mono'>evaluation</span> (section 14).")
    return page(lang, t("Hình F17 · Khái quát hóa ngoài miền (2/2)", "Figure F17 · External generalisation (2/2)"),
        t("Từ studio đến ngoài vườn: khoảng cách rất lớn", "From studio to field: a very large gap"),
        t("Nội miền ≈ 99% nhưng trên ảnh MLDID chỉ khoảng 31–43% (ngẫu nhiên = 20%).", "In-domain ≈ 99% but only about 31–43% on MLDID images (chance = 20%)."),
        pa + '<div style="height:16px"></div>' + pb + '<div style="height:16px"></div>' + pc + '<div style="height:14px"></div>' + nt, foot)
FIGS.append(("F17", "domain_shift_coral", f17, True))

# =============================================================== F18 edge trade-off
def f18(lang):
    t = t_factory(lang)
    t6, t7 = table(6), table(7)
    def size_mb(s):
        m = re.search(r"\(([\d.]+)\s*(KB|MB)\)", str(s))
        v = float(m.group(1)); return v / 1024 if m.group(2) == "KB" else v
    names = [t("Stage 1 (đề xuất)", "Stage 1 (proposed)"), t("Hai tầng τ=0.65 (đề xuất)", "Two-stage τ=0.65 (proposed)"), "MobileNetV3-Small", "MobileNetV2", "ResNet50"]
    ext_fallback = float(t7.iloc[3, 4])
    data = []
    for i in range(5):
        r = t6.iloc[i]
        ext = r.iloc[10]
        ext = float(ext) if str(ext) not in ("nan", "") else ext_fallback
        data.append(dict(name=names[i], lat=float(r.iloc[5]), acc=float(r.iloc[2]), mb=size_mb(r.iloc[1]), ext=ext, ram=float(r.iloc[9]), prop=i < 2))
    def barcell(v, vmax, col, txt, log=False):
        w = (math.log10(v * 1000 + 1) / math.log10(vmax * 1000 + 1) if log else v / vmax) * 100
        return f'<td><div style="display:flex;align-items:center;gap:8px"><div style="height:20px;width:{w*0.62:.0f}px;background:{col};border-radius:5px;flex:none"></div><b style="white-space:nowrap">{txt}</b></div></td>'
    best_lat = min(d["lat"] for d in data); best_acc = max(d["acc"] for d in data); best_ext = max(d["ext"] for d in data); best_mb = min(d["mb"] for d in data)
    rows = ""
    for d in data:
        col = "#15803d" if d["prop"] else "#475569"
        star = lambda cond: " ★" if cond else ""
        mbtxt = f'{d["mb"]*1024:.0f} KB' if d["mb"] < 1 else f'{d["mb"]:.1f} MB'
        rows += (f'<tr><td style="font-weight:800;color:{col}">{d["name"]}</td>' + barcell(d["lat"], 300, "#2563eb", f'{d["lat"]:.1f} ms{star(d["lat"]==best_lat)}')
                 + barcell(d["mb"], 100, "#7c3aed", mbtxt + star(d["mb"] == best_mb), True) + barcell(d["acc"], 100, "#15803d", f'{d["acc"]:.2f}%{star(d["acc"]==best_acc)}')
                 + barcell(d["ext"], 100, "#b91c1c", f'{d["ext"]:.1f}%{star(d["ext"]==best_ext)}') + "</tr>")
    tb = (f'<table class="tbl"><tr><th>{t("Mô hình", "Model")}</th><th>{t("Độ trễ CPU (thấp tốt)", "CPU latency (lower better)")}</th><th>{t("Dung lượng file (log)", "File size (log)")}</th><th>{t("Acc. nội miền", "In-domain acc.")}</th><th>{t("Acc. MLDID zero-shot", "MLDID zero-shot acc.")}</th></tr>{rows}</table>')
    pa = card(t("Một mô hình không thắng mọi tiêu chí (★ = tốt nhất cột)", "No model wins every criterion (★ = best in column)"), tb +
              f'<p class="small muted" style="margin-top:8px">{t("Độ trễ: end-to-end trung bình, CPU một luồng, batch = 1. Acc. nội miền: group-split 8 lớp. MLDID: 5 lớp chung, ngẫu nhiên = 20%. Hai hàng đề xuất lấy MLDID từ canonical-pose (Table 7).", "Latency: mean end-to-end, single CPU thread, batch = 1. In-domain: 8-class group split. MLDID: 5 shared classes, chance = 20%. The two proposed rows use the canonical-pose MLDID figure (Table 7).")}</p>', "blue")
    ram = data[0]["ram"]
    sizes = card(t("Hai kích thước khác nhau — đừng nhầm", "Two different sizes — do not confuse them"),
                 f'<div class="grid2" style="gap:14px"><div class="card tone-green flat" style="padding:10px 14px"><div class="big" style="font-size:36px">{data[0]["mb"]*1024:.1f} KB</div><div>{t("File model Stage 1 (compressor + LR + calibration)", "Stage-1 model file (compressor + LR + calibration)")}</div></div>'
                 f'<div class="card tone-violet flat" style="padding:10px 14px"><div class="big" style="font-size:36px">{data[1]["mb"]:.1f} MB</div><div>{t("File model hai tầng (thêm SVM, MLP, kNN)", "Two-stage model file (adds SVM, MLP, kNN)")}</div></div></div>'
                 f'<div class="note bad" style="margin-top:10px"><b>≈ {ram:,.0f} MB</b> {t("là RAM của <b>tiến trình Python</b> khi benchmark (RSS) — không phải “480 KB RAM”.", "is the RSS of the <b>Python process</b> during benchmarking — not “480 KB of RAM”.")}</div>', "slate")
    msg = note(t("<b>Cách nói an toàn:</b> “Pipeline đề xuất nhẹ và chạy CPU một luồng, nhưng ba CNN transfer-learning đạt accuracy cao hơn cả nội miền lẫn MLDID; mọi mô hình đều tụt mạnh khi sang MLDID.” Hãy đối chiếu thứ hạng độ trễ với snapshot số liệu đang dùng.", "<b>Safe wording:</b> “The proposed pipeline is light and runs single-threaded on CPU, but the three transfer-learned CNNs reach higher accuracy both in-domain and on MLDID; every model drops sharply on MLDID.” Check the latency ranking against the data snapshot you cite."), "warn")
    foot = t("Số liệu: Table 6 và Table 7 (", "Data: Table 6 and Table 7 (") + SNAPSHOT["name"] + t("). Thứ hạng độ trễ giữa pipeline đề xuất và MobileNetV3-Small khác nhau giữa các snapshot v5-locked / v8-rerun.", "). The latency ranking between the proposed pipeline and MobileNetV3-Small differs between the v5-locked and v8-rerun snapshots.")
    return page(lang, t("Hình F18 · Đánh đổi Edge AI", "Figure F18 · Edge-AI trade-offs"),
        t("Tốc độ, dung lượng và độ chính xác: bức tranh đầy đủ", "Speed, size and accuracy: the full picture"),
        t("So pipeline đề xuất với ba CNN transfer-learning trên cùng phép benchmark CPU.", "Comparing the proposed pipeline with three transfer-learned CNNs on the same CPU benchmark."),
        pa + '<div style="height:16px"></div>' + sizes + '<div style="height:14px"></div>' + msg, foot)
FIGS.append(("F18", "edge_tradeoff_table", f18, True))

# =============================================================== F19 evidence map
def f19(lang):
    t = t_factory(lang)
    t1, t2, t3, t4, t5, t6, t7 = [table(i) for i in range(1, 8)]
    ncl = int(t1.iloc[:, 3].sum())
    m = lambda df, pref: df[df.iloc[:, 0].astype(str).str.startswith(pref)].iloc[0]
    r4 = t4[t4.iloc[:, 1].round(2) == 0.65].iloc[0]
    rows = [
        ("1", t("Có rò rỉ danh tính mẫu vật không?", "Is there specimen-identity leakage?"), f"{ncl:,} / 4,000 {t('nhóm', 'groups')}; random split rò {float(t1.iloc[0,6]):.1f}%", t("Random split bị phồng; cần chia theo nhóm", "Random split is inflated; group split is needed"), t("Không chứng minh nhóm nào là “cùng lá” 100% (ngưỡng heuristic)", "Does not prove every group is truly one leaf (heuristic thresholds)")),
        ("2", t("Mô hình có học đường tắt từ nền?", "Does the model learn background shortcuts?"), f"{t('Chỉ nền', 'Background only')} {float(t2.iloc[2,2]):.2f}% · {t('góc', 'corners')} {float(t2.iloc[3,2]):.2f}% · metadata {float(t2.iloc[4,2]):.2f}%", t("Nền/khung ảnh chứa tín hiệu lớp (ngẫu nhiên 12.5%)", "Background/framing carries class signal (chance 12.5%)"), t("Không cho biết mô hình chính dùng đường tắt bao nhiêu", "Does not say how much the final model relies on it")),
        ("3", t("Từng thành phần có đóng góp?", "Does each component contribute?"), f"M2 {float(m(t3,'M2.').iloc[3]):.2f}% → M4 {float(m(t3,'M4.').iloc[3]):.2f}% → M9 {float(m(t3,'M9.').iloc[3]):.2f}% → M10 {float(m(t3,'M10.').iloc[3]):.2f}%", t("Thêm HOG thô làm giảm; Block-PCA phục hồi", "Raw HOG hurts; Block-PCA recovers"), t("M2 (80 D) đã gần M10: lợi ích tăng thêm nhỏ", "M2 (80 D) is already near M10: the extra gain is small")),
        ("4", t("Cổng hai tầng có ích?", "Is the two-stage gate useful?"), f"{float(t4.iloc[0,4]):.2f}% → {float(r4.iloc[4]):.2f}% ({float(r4.iloc[3]):.2f}% {t('chuyển', 'routed')})", t("Cải thiện nhỏ với chi phí thêm rất thấp", "Small improvement at very low added cost"), t("CI chồng lấn mạnh; không phải bảo đảm đúng", "CIs overlap heavily; not a guarantee of correctness")),
        ("5", t("Chịu được ảnh xấu?", "Robust to bad photos?"), f"σ=10: {float(t5.iloc[2,1]):.2f} → {float(t5.iloc[2,4]):.2f} Macro-F1", t("Cổng chất lượng tốt hơn Raw và CLAHE luôn bật", "Quality gate beats Raw and always-on CLAHE"), t("Nhiễu/lóa mô phỏng trên ảnh test, không phải camera thực", "Simulated noise/glare on test images, not real cameras")),
        ("6", t("Đủ nhanh / nhẹ cho edge?", "Fast and light enough for edge?"), f"{float(t6.iloc[0,5]):.1f} ms · {t('Stage 1', 'Stage 1')} 480 KB", t("Chạy CPU một luồng, file nhỏ", "Single-thread CPU, small file"), t("Không phải đo trên điện thoại/MCU; RAM tiến trình ~GB", "Not measured on phone/MCU; process RAM is ~GB")),
        ("7", t("Có chạy được ngoài vườn?", "Does it work in the field?"), f"{float(t7.iloc[0,4]):.1f}% → {float(t7.iloc[1,4]):.1f}% / {float(t7.iloc[3,4]):.1f}% (MLDID)", t("Chuẩn hóa pose giúp phần nào", "Pose normalisation helps somewhat"), t("Khái quát hóa ngoài miền còn yếu (ngẫu nhiên 20%)", "External generalisation is still weak (chance 20%)")),
    ]
    trs = "".join(f'<tr><td>{num(n, ["blue","red","violet","teal","green","amber","slate"][int(n)-1])}</td><td style="font-weight:700;width:190px">{q}</td><td style="font-size:17.5px;width:250px;font-weight:600">{res}</td><td class="ok" style="font-weight:600;font-size:18px">✔ {sup}</td><td class="no" style="font-weight:600;font-size:18px">✘ {no}</td></tr>' for n, q, res, sup, no in rows)
    tb = f'<table class="tbl"><tr><th></th><th>{t("Câu hỏi", "Question")}</th><th>{t("Kết quả chính", "Key result")}</th><th>{t("Hỗ trợ cho", "Supports")}</th><th>{t("KHÔNG chứng minh", "Does NOT show")}</th></tr>{trs}</table>'
    foot = t("Số liệu: Table 1–7 (", "Data: Tables 1–7 (") + SNAPSHOT["name"] + t("), file CSV trong results/tables. Cột “KHÔNG chứng minh” là nhận định thận trọng của gói hình, cần tác giả xác nhận.", "), CSV files in results/tables. The “Does NOT show” column is this pack’s cautious reading and needs author confirmation.")
    return page(lang, t("Hình F19 · Bản đồ bằng chứng", "Figure F19 · Evidence map"),
        t("Mỗi bảng kết quả chứng minh điều gì — và không chứng minh điều gì", "What each results table proves — and what it does not"),
        t("Dùng khi vấn đáp: nêu kết quả cùng giới hạn của nó.", "Use in the defense: state the result together with its limit."), tb, foot)
FIGS.append(("F19", "evidence_map_tables", f19, True))

# =============================================================== F20 code map
def f20(lang):
    t = t_factory(lang)
    mods = [
        ("config.py", "blue", t("Hằng số: SEED (20261022), IMG_SIZE, số chiều từng nhánh, danh sách lớp", "Constants: SEED (20261022), IMG_SIZE, per-branch dims, class lists"), "§1–5", "—"),
        ("audit.py", "red", "compute_phash_and_hsv_signature · build_audited_manifest · run_background_shortcut_audit", "§6 (6.1–6.3), §8", "F03 F04 F05 · Table 1–2"),
        ("eda.py", "slate", t("Phân tích khám phá: hình học, độ phân giải, màu, tương phản (MangoLeafBD và MLDID)", "Exploratory analysis: geometry, resolution, colour, contrast (MangoLeafBD and MLDID)"), "§6.4 (v8_eda)", t("Fig 15–16 hiện có", "existing Fig 15–16")),
        ("preprocessing.py", "green", "segment_plant_organ_roi · apply_adaptive_quality_preprocessing · canonicalize_leaf_organ_image", "§7 & §9", "F06 F07 F16"),
        ("features.py", "amber", "extract_fast_all_branches · compute_hog_128 · fast_vectorized_lbp_28d · 5-Patch · MGCT", "§7 & §9", "F08–F11"),
        ("models.py", "violet", "BlockPCACompressor · CalibratedConfidenceGatedSystem · coral_align_features · compute_ece_and_aurc", "§10–11", "F12 F13 F14 · Table 3–4"),
        ("evaluation.py", "teal", t("Ablation, robustness, benchmark CPU, ngoài miền, bootstrap, McNemar", "Ablation, robustness, CPU benchmark, external, bootstrap, McNemar"), "§12–14", "F15 F17 F18 · Table 3–7"),
        ("visualization.py", "pink", t("Vẽ các hình kết quả (biểu đồ từ code)", "Result plots drawn from code"), "§15–17", t("Fig 01–14 hiện có", "existing Fig 01–14")),
    ]
    trs = "".join(f'<tr><td><span class="tone-{tone}"><span class="pill solid">{n}</span></span></td><td style="font-size:17.5px">{d}</td><td class="mono" style="font-size:17px;text-align:center">{sec}</td><td style="font-size:17.5px;font-weight:700">{out}</td></tr>' for n, tone, d, sec, out in mods)
    tb = f'<table class="tbl"><tr><th>src/mango_edge_cv/</th><th>{t("Nội dung chính", "Main content")}</th><th>{t("Mục notebook v5", "Notebook v5 §")}</th><th>{t("Hình / bảng", "Figures / tables")}</th></tr>{trs}</table>'
    pa = card(t("Mỗi module làm gì và nằm ở đâu trong notebook", "What each module does and where it sits in the notebook"), tb, "blue")
    # flow
    chain = "".join(x for x in [pill("config", "blue", True), arrow("right", "slate", 26), pill("audit", "red", True), arrow("right", "slate", 26), pill("preprocessing", "green", True), arrow("right", "slate", 26), pill("features", "amber", True), arrow("right", "slate", 26), pill("models", "violet", True), arrow("right", "slate", 26), pill("evaluation", "teal", True)])
    flow = card(t("Luồng dữ liệu giữa các module", "Data flow between modules"), f'<div class="row" style="align-items:center;justify-content:center;gap:6px;flex-wrap:wrap">{chain}</div>', "slate")
    qa = [
        (t("Vì sao không dùng train_test_split thường?", "Why not a plain train_test_split?"), "audit.build_audited_manifest", "F03–F05"),
        (t("Tách lá bằng gì? Có phải mạng học sâu?", "How is the leaf segmented? Is it deep learning?"), "preprocessing.segment_plant_organ_roi", "F06"),
        (t("Khi nào khử nhiễu / giảm lóa / tăng tương phản?", "When do you denoise / fix glare / raise contrast?"), "preprocessing.apply_adaptive_quality_preprocessing", "F07"),
        (t("2,003 chiều lấy từ đâu?", "Where do the 2,003 dimensions come from?"), "features.extract_fast_all_branches", "F08–F11"),
        (t("Vì sao nén còn 303 chiều?", "Why compress to 303 dimensions?"), "models.BlockPCACompressor", "F12"),
        (t("Ngưỡng 0.65 chọn thế nào?", "How was the 0.65 threshold chosen?"), "models.CalibratedConfidenceGatedSystem.fit_and_calibrate", "F13 F14"),
        (t("Kết quả ngoài vườn ra sao?", "What happens in the field?"), "evaluation (§14) · preprocessing.canonicalize_leaf_organ_image", "F16 F17"),
    ]
    q = "".join(f'<tr><td style="font-weight:700">{a}</td><td class="mono" style="font-size:16.5px">{b}</td><td style="font-weight:800;color:#1d4ed8;white-space:nowrap">{c}</td></tr>' for a, b, c in qa)
    pq = card(t("Câu hỏi vấn đáp → mở file nào, xem hình nào", "Defense question → which file, which figure"), f'<table class="tbl"><tr><th>{t("Câu hỏi", "Question")}</th><th>{t("Hàm / file", "Function / file")}</th><th>{t("Hình", "Figure")}</th></tr>{q}</table>', "violet")
    nt = note(t("<b>Nhớ:</b> README của notebooks coi <b>notebook v5</b> là artifact nghiên cứu chính; package <span class=\"mono\">src/mango_edge_cv</span> là bản hỗ trợ. Khi cần chi tiết chính xác, đối chiếu cả hai.", "<b>Remember:</b> the notebooks README treats the <b>v5 notebook</b> as the primary research artifact; the <span class=\"mono\">src/mango_edge_cv</span> package is supporting. When exact detail matters, compare both."), "info")
    foot = t("Nguồn: notebooks/README.md (bảng “Mapping Notebook Sections to Supporting Repository Modules”) và tên hàm trong src/mango_edge_cv.", "Source: notebooks/README.md (“Mapping Notebook Sections to Supporting Repository Modules”) and function names in src/mango_edge_cv.")
    return page(lang, t("Hình F20 · Bản đồ mã nguồn", "Figure F20 · Code map"),
        t("Biết ngay khái niệm nào nằm ở file nào", "Know at a glance which concept lives in which file"),
        t("Module → hàm → mục notebook → hình/bảng, kèm bảng tra cho phần vấn đáp.", "Module → function → notebook section → figure/table, plus a lookup for the defense."),
        pa + '<div style="height:16px"></div>' + flow + '<div style="height:16px"></div>' + pq + '<div style="height:14px"></div>' + nt, foot)
FIGS.append(("F20", "code_map_modules", f20, False))
