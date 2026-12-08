#!/usr/bin/env python3
"""Build all illustration HTML files and render them to PNG (Playwright + Chromium).

    python tools/build.py                       # all figures, both languages, v5_locked data
    python tools/build.py --only F01 F05        # subset
    python tools/build.py --snapshot v8_rerun --outdir figures_alt_v8_rerun   # alternative numbers
"""
from __future__ import annotations
import argparse, importlib, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import lib

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*", default=None)
ap.add_argument("--langs", nargs="*", default=["vi", "en"])
ap.add_argument("--snapshot", default="v5_locked", choices=["v5_locked", "v8_rerun"])
ap.add_argument("--outdir", default="figures")
ap.add_argument("--scale", type=float, default=1.5)
ap.add_argument("--no-render", action="store_true")
args = ap.parse_args()
lib.SNAPSHOT["name"] = args.snapshot

MODULES = ["figs_a", "figs_b", "figs_c", "figs_d"]
FIGS = []
for m in MODULES:
    try:
        mod = importlib.import_module(m)
    except ModuleNotFoundError:
        continue
    FIGS += mod.FIGS            # (id, slug, fn(lang)->html, needs_snapshot)
if args.only:
    FIGS = [f for f in FIGS if any(f[0].startswith(o) for o in args.only)]
if args.snapshot != "v5_locked":
    FIGS = [f for f in FIGS if f[3]]        # only figures whose numbers come from a snapshot

SRC = lib.SRC
OUT = lib.ROOT / args.outdir
report = []
if not args.no_render:
    from playwright.sync_api import sync_playwright
    pw = sync_playwright().start()
    browser = pw.chromium.launch()
for fid, slug, fn, _ in FIGS:
    for lang in args.langs:
        html = fn(lang)
        suffix = "" if args.snapshot == "v5_locked" else f".{args.snapshot}"
        hp = SRC / f"{fid}_{slug}{suffix}.{lang}.html"
        hp.write_text(html, encoding="utf-8")
        if args.no_render:
            continue
        ctx = browser.new_context(viewport={"width": 1200, "height": 900}, device_scale_factor=args.scale)
        pg = ctx.new_page()
        pg.goto(hp.as_uri())
        pg.evaluate("document.fonts.ready")
        pg.wait_for_timeout(250)
        issues = pg.evaluate("""() => {
          const out=[]; const fig=document.getElementById('fig'); const W=fig.clientWidth;
          if (document.documentElement.scrollWidth>W+1) out.push('PAGE-H-OVERFLOW '+document.documentElement.scrollWidth);
          fig.querySelectorAll('*').forEach(e=>{
            if(e.closest('svg')&&e.tagName.toLowerCase()!=='svg') return;
            const cs=getComputedStyle(e); if(cs.display==='inline'||cs.display==='none') return;
            if(e.clientWidth>0 && e.scrollWidth>e.clientWidth+2 && !['IMG','svg'].includes(e.tagName)) out.push('X-OVERFLOW <'+e.tagName+' '+(e.className&&e.className.baseVal===undefined?e.className:'')+'> '+(e.textContent||'').trim().slice(0,40));
            const r=e.getBoundingClientRect(); const fr=fig.getBoundingClientRect();
            if(r.width>0 && (r.right>fr.right+1||r.left<fr.left-1)) out.push('OUT-OF-FIG <'+e.tagName+'> '+(e.textContent||'').trim().slice(0,40));
          });
          return out.slice(0,8); }""")
        d = OUT / lang; d.mkdir(parents=True, exist_ok=True)
        el = pg.query_selector("#fig")
        outp = d / f"{fid}_{slug}.png"
        el.screenshot(path=str(outp))
        try:
            from PIL import Image
            Image.open(outp).convert("RGB").save(outp, optimize=True)
        except Exception:
            pass
        hgt = pg.evaluate("document.getElementById('fig').getBoundingClientRect().height")
        report.append((fid, lang, int(hgt), issues))
        print(f"{fid}_{slug}.{lang}  h={int(hgt)}px  " + ("OK" if not issues else "ISSUES: " + " | ".join(issues)))
        ctx.close()
if not args.no_render:
    browser.close(); pw.stop()
