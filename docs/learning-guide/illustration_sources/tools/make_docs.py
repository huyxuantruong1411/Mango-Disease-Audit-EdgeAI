#!/usr/bin/env python3
"""Generate FIGURE_CATALOG.md, MANIFEST.json, snippets/, gallery.html from catalog.py."""
import json, hashlib
from pathlib import Path
from catalog import F, CH
ROOT = Path(__file__).resolve().parents[1]
(ROOT / "docs").mkdir(exist_ok=True); (ROOT / "snippets" / "vi").mkdir(parents=True, exist_ok=True); (ROOT / "snippets" / "en").mkdir(parents=True, exist_ok=True)

def fname(f): return f"{f['id']}_{f['slug']}.png"
def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None

# ---------------------------------------------------------------- MANIFEST.json
man = {"pack": "mango-edge-ai illustration pack", "version": "1.0", "default_snapshot": "v5_locked",
       "languages": ["vi", "en"], "figures": []}
for f in F:
    rec = dict(id=f["id"], file=fname(f), chapter=f["ch"], replaces_learning_guide_svg=f["replaces"],
               numbers_depend_on_snapshot=f["numeric"], alt_snapshot_file=(f"figures_alt_v8_rerun/<lang>/{fname(f)}" if f["numeric"] else None),
               source_data=f["src"], title={"vi": f["vi"][0], "en": f["en"][0]}, caption={"vi": f["vi"][1], "en": f["en"][1]}, alt={"vi": f["vi"][2], "en": f["en"][2]},
               html_source={"vi": f"src_html/{f['id']}_{f['slug']}.vi.html", "en": f"src_html/{f['id']}_{f['slug']}.en.html"},
               target_chapter_files={"vi": f"docs/learning-guide/vi/{CH[f['ch']][0]}", "en": f"docs/learning-guide/en/{CH[f['ch']][1]}"},
               extra_placement=f["extra"] or None,
               md5={l: md5(ROOT / "figures" / l / fname(f)) for l in ("vi", "en")})
    man["figures"].append(rec)
(ROOT / "MANIFEST.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")

# ---------------------------------------------------------------- FIGURE_CATALOG.md
L = ["# Figure catalogue (20 figures × 2 languages)", "",
     "Generated from `tools/catalog.py`. All figures are 1,800 px wide PNGs (rendered from `src_html/*.html`).",
     "Column **Numbers** says whether the figure prints values taken from `Table*.csv` snapshots (then an alternative render exists in `figures_alt_v8_rerun/`).", "",
     "| ID | File | Learning-guide chapter | Replaces | Numbers | Source data / code |", "|---|---|---|---|---|---|"]
for f in F:
    L.append(f"| {f['id']} | `{fname(f)}` | {f['ch']} | {('`'+f['replaces']+'`') if f['replaces'] else '— (new)'} | {'snapshot' if f['numeric'] else 'static / computed'} | {f['src']} |")
L += ["", "## Titles, captions and alt text", ""]
for f in F:
    L += [f"### {f['id']} — {f['en'][0]}  /  {f['vi'][0]}", "",
          f"- **EN caption:** {f['en'][1]}", f"- **VI caption:** {f['vi'][1]}", f"- **EN alt:** {f['en'][2]}", f"- **VI alt:** {f['vi'][2]}",
          f"- **Primary placement:** `docs/learning-guide/vi/{CH[f['ch']][0]}` and `docs/learning-guide/en/{CH[f['ch']][1]}`" + (f"; also: {f['extra']}" if f['extra'] else ""), ""]
(ROOT / "docs" / "FIGURE_CATALOG.md").write_text("\n".join(L), encoding="utf-8")

# ---------------------------------------------------------------- snippets per chapter (idempotent markers)
for lang, idx in (("vi", 0), ("en", 1)):
    for ch, names in CH.items():
        blocks = []
        for f in F:
            if f["ch"] != ch: continue
            t, cap, alt = f[lang]
            repl = f"\n<!-- replaces ../assets/{lang}/{f['replaces']} (keep or remove the old reference) -->" if f["replaces"] else ""
            blocks.append(f"<!-- BEGIN illustration {f['id']} -->\n![{alt}](../assets/{lang}/{fname(f)})\n\n*{cap}*{repl}\n<!-- END illustration {f['id']} -->\n")
        (ROOT / "snippets" / lang / names[idx]).write_text("\n".join(blocks), encoding="utf-8")

# root README section
for lang in ("vi", "en"):
    head = {"vi": ("## Hướng dẫn trực quan", "Các hình dưới đây giải thích pipeline từ đầu cho người mới. Toàn bộ 20 hình và giải thích chi tiết nằm trong [learning-guide](docs/learning-guide/README.md)."),
            "en": ("## Visual guide", "The figures below explain the pipeline from first principles. All 20 figures and the detailed explanations live in the [learning guide](docs/learning-guide/README.md).")}[lang]
    pick = ["F01", "F05", "F12", "F14", "F17"]
    body = [f"<!-- BEGIN visual-guide-{lang} -->", head[0], "", head[1], ""]
    for f in F:
        if f["id"] in pick:
            body += [f"![{f[lang][2]}](docs/learning-guide/assets/{lang}/{fname(f)})", "", f"*{f[lang][1]}*", ""]
    body.append(f"<!-- END visual-guide-{lang} -->")
    (ROOT / "snippets" / f"ROOT_README_SECTION.{lang}.md").write_text("\n".join(body), encoding="utf-8")

# ---------------------------------------------------------------- gallery.html
cards = "".join(f'<section data-id="{f["id"]}"><h2>{f["id"]} · <span class="vi">{f["vi"][0]}</span><span class="en">{f["en"][0]}</span></h2>'
                f'<img class="vi" loading="lazy" src="figures/vi/{fname(f)}"><img class="en" loading="lazy" src="figures/en/{fname(f)}">'
                f'<p class="vi">{f["vi"][1]}</p><p class="en">{f["en"][1]}</p></section>' for f in F)
html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Mango-Disease-Audit-EdgeAI · illustration gallery</title>
<style>body{{font-family:Inter,Arial,sans-serif;margin:0;background:#f1f5f9;color:#0f172a}}header{{position:sticky;top:0;background:#0f172a;color:#fff;padding:12px 24px;display:flex;gap:16px;align-items:center;z-index:5}}
button{{font:700 16px Inter,Arial;padding:6px 14px;border-radius:8px;border:0;cursor:pointer}}main{{max-width:1100px;margin:0 auto;padding:24px}}section{{background:#fff;border-radius:16px;padding:20px;margin-bottom:28px;box-shadow:0 2px 8px #0002}}
img{{width:100%;border:1px solid #cbd5e1;border-radius:10px}}h2{{margin:0 0 12px}}p{{color:#475569;font-size:17px}}body.vi .en{{display:none}}body.en .vi{{display:none}}</style></head>
<body class="vi"><header><b>Mango-Disease-Audit-EdgeAI · 20 figures</b><button onclick="document.body.className='vi'">Tiếng Việt</button><button onclick="document.body.className='en'">English</button></header><main>{cards}</main></body></html>"""
(ROOT / "gallery.html").write_text(html, encoding="utf-8")
print("docs, manifest, snippets, gallery written;", len(F), "figures")
