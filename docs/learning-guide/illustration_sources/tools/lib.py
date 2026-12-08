"""Shared design system + helpers for the Mango-Disease-Audit-EdgeAI illustration pack."""
from __future__ import annotations
import json, html as _html
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src_html"
META = json.load(open(SRC / "assets" / "meta.json"))
SNAPSHOT = {"name": "v5_locked"}          # switched by build.py --snapshot

PAL = dict(ink="#0f172a", muted="#475569", line="#cbd5e1", bg="#f8fafc",
           blue="#2563eb", teal="#0f766e", violet="#6d28d9", amber="#b45309", red="#b91c1c", green="#15803d", slate="#334155", pink="#be185d")
LIGHT = dict(blue="#eff6ff", teal="#f0fdfa", violet="#f5f3ff", amber="#fffbeb", red="#fef2f2", green="#f0fdf4", slate="#f1f5f9", pink="#fdf2f8")
MID = dict(blue="#bfdbfe", teal="#99f6e4", violet="#ddd6fe", amber="#fde68a", red="#fecaca", green="#bbf7d0", slate="#cbd5e1", pink="#fbcfe8")

CSS = """
@font-face{font-family:'InterPack';src:url('FONT/Inter-Regular.otf');font-weight:400}
@font-face{font-family:'InterPack';src:url('FONT/Inter-Medium.otf');font-weight:500}
@font-face{font-family:'InterPack';src:url('FONT/Inter-SemiBold.otf');font-weight:600}
@font-face{font-family:'InterPack';src:url('FONT/Inter-Bold.otf');font-weight:700}
@font-face{font-family:'InterPack';src:url('FONT/Inter-ExtraBold.otf');font-weight:800}
@font-face{font-family:'MonoPack';src:url('FONT/DejaVuSansMono.ttf');font-weight:400}
@font-face{font-family:'MonoPack';src:url('FONT/DejaVuSansMono-Bold.ttf');font-weight:700}
*{box-sizing:border-box}
html,body{margin:0;background:#fff}
body{font-family:'InterPack','Inter','Segoe UI',Arial,sans-serif;color:#0f172a;font-size:20px;line-height:1.38;-webkit-font-smoothing:antialiased}
.fig{width:1200px;padding:34px 42px 30px;background:#fff;position:relative}
.kicker{font-size:17px;font-weight:800;letter-spacing:.09em;text-transform:uppercase;color:#2563eb}
h1{font-size:39px;line-height:1.14;font-weight:800;margin:6px 0 8px;letter-spacing:-.01em}
.sub{font-size:21px;color:#475569;margin:0 0 6px;font-weight:500}
.rule{height:4px;background:#0f172a;border-radius:2px;margin:16px 0 22px}
.foot{margin-top:22px;padding-top:12px;border-top:2px solid #e2e8f0;font-size:16px;color:#64748b;line-height:1.4}
.foot b{color:#334155}
.row{display:flex;gap:18px}.col{display:flex;flex-direction:column;gap:16px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}
.grid5{display:grid;grid-template-columns:repeat(5,1fr);gap:14px}
.card{border:2.5px solid var(--c,#2563eb);background:var(--l,#eff6ff);border-radius:18px;padding:16px 20px 18px;position:relative}
.card.flat{background:#fff}
.card h3{margin:0 0 8px;font-size:25px;line-height:1.2;font-weight:800;color:var(--c)}
.card h4{margin:0 0 6px;font-size:21px;line-height:1.2;font-weight:800;color:var(--c)}
.card p{margin:6px 0}
.card ul{margin:6px 0 0 0;padding-left:22px}.card li{margin:4px 0}
.tone-blue{--c:#2563eb;--l:#eff6ff;--m:#bfdbfe}.tone-teal{--c:#0f766e;--l:#f0fdfa;--m:#99f6e4}
.tone-violet{--c:#6d28d9;--l:#f5f3ff;--m:#ddd6fe}.tone-amber{--c:#b45309;--l:#fffbeb;--m:#fde68a}
.tone-red{--c:#b91c1c;--l:#fef2f2;--m:#fecaca}.tone-green{--c:#15803d;--l:#f0fdf4;--m:#bbf7d0}
.tone-slate{--c:#334155;--l:#f1f5f9;--m:#cbd5e1}.tone-pink{--c:#be185d;--l:#fdf2f8;--m:#fbcfe8}
.pill{display:inline-block;padding:3px 12px;border-radius:999px;background:var(--m,#bfdbfe);color:var(--c,#1e3a8a);font-weight:800;font-size:17px;white-space:nowrap}
.pill.solid{background:var(--c);color:#fff}
.badge{position:absolute;top:-14px;right:16px;padding:3px 12px;border-radius:999px;background:var(--c);color:#fff;font-weight:800;font-size:17px}
.num{display:inline-flex;align-items:center;justify-content:center;width:36px;height:36px;border-radius:50%;background:var(--c);color:#fff;font-weight:800;font-size:20px;flex:none}
.mono{font-family:'MonoPack','DejaVu Sans Mono',Consolas,monospace;font-size:.88em}
.eq{font-family:'InterPack','Inter',Arial,sans-serif;font-weight:700;font-size:20.5px;background:#fff;border:2px solid var(--m,#cbd5e1);border-left:6px solid var(--c,#2563eb);border-radius:10px;padding:8px 14px;margin:8px 0;line-height:1.5}
.big{font-size:44px;font-weight:800;line-height:1;color:var(--c)}
.cap{font-size:17px;color:#475569;line-height:1.3;margin-top:5px;text-align:center}
.im{display:block;border:2px solid #94a3b8;border-radius:10px;background:#fff;image-rendering:auto}
.im.px{image-rendering:pixelated}
.imc{display:flex;flex-direction:column;align-items:center}
.arrow{flex:none;display:flex;align-items:center;justify-content:center}
.tbl{border-collapse:separate;border-spacing:0;width:100%;font-size:19px}
.tbl th{background:#0f172a;color:#fff;text-align:left;padding:8px 12px;font-weight:700;font-size:17px}
.tbl th:first-child{border-radius:10px 0 0 0}.tbl th:last-child{border-radius:0 10px 0 0}
.tbl td{padding:7px 12px;border-bottom:2px solid #e2e8f0;vertical-align:middle}
.tbl tr:nth-child(even) td{background:#f8fafc}
.ok{color:#15803d;font-weight:800}.no{color:#b91c1c;font-weight:800}.warn{color:#b45309;font-weight:800}
.hl{background:#fef08a;padding:0 4px;border-radius:4px}
.muted{color:#475569}.c-blue{color:#2563eb}.c-red{color:#b91c1c}.c-green{color:#15803d}.c-amber{color:#b45309}.c-violet{color:#6d28d9}.c-teal{color:#0f766e}
.small{font-size:17px}.tiny{font-size:16px}
.note{border-radius:12px;padding:10px 16px;font-size:19px;background:#fffbeb;border:2px solid #fcd34d;color:#78350f}
.note.bad{background:#fef2f2;border-color:#fca5a5;color:#7f1d1d}.note.good{background:#f0fdf4;border-color:#86efac;color:#14532d}.note.info{background:#eff6ff;border-color:#93c5fd;color:#1e3a8a}
.cell{display:inline-block}
sub,sup{font-size:.7em;line-height:0}
"""

def t_factory(lang):
    def t(vi, en):
        return vi if lang == "vi" else en
    return t

def im(name, w=None, h=None, cls="", alt="", px=False):
    st = []
    if w: st.append(f"width:{w}px")
    if h: st.append(f"height:{h}px")
    c = ("im px " if px else "im ") + cls
    return f'<img class="{c}" src="assets/{name}.png" alt="{_html.escape(alt)}" style="{";".join(st)}">'

def imc(name, caption, w=None, h=None, px=False, cap_w=None):
    st = f' style="max-width:{cap_w}px"' if cap_w else ""
    return f'<div class="imc"{st}>{im(name, w, h, px=px)}<div class="cap">{caption}</div></div>'

def card(title, body, tone="blue", badge=None, h="h3", cls="", style=""):
    b = f'<span class="badge">{badge}</span>' if badge else ""
    tt = f"<{h}>{title}</{h}>" if title else ""
    return f'<div class="card tone-{tone} {cls}" style="{style}">{b}{tt}{body}</div>'

def pill(text, tone="blue", solid=False):
    return f'<span class="tone-{tone}"><span class="pill{" solid" if solid else ""}">{text}</span></span>'

def num(n, tone="blue"):
    return f'<span class="tone-{tone}"><span class="num">{n}</span></span>'

def eq(text, tone="blue"):
    return f'<div class="tone-{tone}"><div class="eq">{text}</div></div>'

def note(text, kind=""):
    return f'<div class="note {kind}">{text}</div>'

def arrow(direction="right", tone="slate", size=44, label=None):
    c = PAL[tone]
    paths = {"right": "M6 22 H34 M24 11 L35 22 L24 33", "down": "M22 6 V34 M11 24 L22 35 L33 24",
             "up": "M22 38 V10 M11 20 L22 9 L33 20", "left": "M38 22 H10 M20 11 L9 22 L20 33"}
    lab = f'<div style="font-size:16px;font-weight:700;color:{c};text-align:center;line-height:1.1">{label}</div>' if label else ""
    return (f'<div class="arrow" style="flex-direction:column">{lab}<svg width="{size}" height="{size}" viewBox="0 0 44 44">'
            f'<path d="{paths[direction]}" fill="none" stroke="{c}" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/></svg></div>')

def page(lang, kicker, title, sub, body, foot):
    css = CSS.replace("FONT/", "fonts/")
    return (f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8"><title>{_html.escape(title)}</title>'
            f'<style>{css}</style></head><body><div class="fig" id="fig">'
            f'<div class="kicker">{kicker}</div><h1>{title}</h1><p class="sub">{sub}</p><div class="rule"></div>'
            f'{body}<div class="foot">{foot}</div></div></body></html>')

# ----------------------------------------------------------------- data access
def snap_dir(name=None):
    return ROOT / "data" / f"snapshot_{name or SNAPSHOT['name']}"

def table(n, name=None) -> pd.DataFrame:
    d = snap_dir(name)
    f = sorted(d.glob(f"Table{n}_*.csv"))[0]
    return pd.read_csv(f, encoding="utf-8-sig")

def snap_label(lang):
    n = SNAPSHOT["name"]
    return {"v5_locked": ("Số liệu: snapshot <b>v5-locked</b> (khớp README / results/tables của repo)", "Data: <b>v5-locked</b> snapshot (matches repo README / results/tables)"),
            "v8_rerun": ("Số liệu: snapshot <b>v8-rerun</b> (CSV chạy lại, khác một số giá trị so với v5-locked)", "Data: <b>v8-rerun</b> snapshot (re-run CSVs; some values differ from v5-locked)")}[n][0 if lang == "vi" else 1]

SYN_VI = "Ảnh lá là <b>minh họa tổng hợp</b> (không phải ảnh MangoLeafBD/MLDID); bản đồ trung gian được tính bằng code thật <span class='mono'>src/mango_edge_cv</span>."
SYN_EN = "Leaf pictures are <b>synthetic illustrations</b> (not MangoLeafBD/MLDID images); intermediate maps are computed with the real <span class='mono'>src/mango_edge_cv</span> code."
def syn(lang): return SYN_VI if lang == "vi" else SYN_EN

def f2(x, d=2): return f"{float(x):.{d}f}"

# ---------------------------------------------------------------- tiny svg chart helpers
def svg_open(w, h): return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="display:block;max-width:100%;height:auto;font-family:InterPack,Inter,Arial,sans-serif">'
def stext(x, y, s, size=18, fill="#0f172a", weight=600, anchor="start", extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}" {extra}>{s}</text>'
def srect(x, y, w, h, fill, stroke="none", rx=8, sw=2): return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
def sline(x1, y1, x2, y2, stroke="#64748b", sw=2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{d}/>'
