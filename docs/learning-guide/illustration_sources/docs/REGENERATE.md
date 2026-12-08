# Regenerating or editing figures

Requirements: Python ≥ 3.10, `pip install -r tools/requirements.txt`, `python -m playwright install chromium`. Fonts (Inter, DejaVu Sans Mono) are bundled in `src_html/fonts/` (SIL OFL / Bitstream Vera licences).

```bash
# from the repo root, with the pack at docs/learning-guide/illustration_sources/
cd docs/learning-guide/illustration_sources
python tools/assets.py                      # real repo code on synthetic leaves -> src_html/assets/*.png + meta.json  (auto-finds repo root)
python tools/build.py --outdir ../assets    # writes ../assets/{vi,en}/F##_*.png and src_html/F##_*.{vi,en}.html
python tools/build.py --snapshot v8_rerun --outdir figures_alt_v8_rerun   # alternative numbers (10 figures)
python tools/build.py --only F07 F14        # subset
python tools/compare_snapshots.py           # rewrites docs/SNAPSHOT_DIFF.csv
python tools/make_docs.py                   # rewrites FIGURE_CATALOG.md, MANIFEST.json, snippets/, gallery.html
```
`build.py` prints a layout check per figure (text overflow, out-of-canvas elements). "OK" means none found; still open the PNG.

## Editing
- Text and layout of a figure: `tools/figs_a.py` (F01–F05), `figs_b.py` (F06–F11), `figs_c.py` (F12–F15), `figs_d.py` (F16–F20). Each function `fNN(lang)` builds one HTML page; every string is `t("vi", "en")`.
- Palette, fonts, components: `tools/lib.py` (`card`, `pill`, `eq`, `note`, `arrow`, `imc`, SVG helpers).
- Titles/captions/alt text/placement: `tools/catalog.py`, then re-run `make_docs.py`.
- To add a figure: add `fNN`, append to `FIGS` (`(id, slug, fn, uses_snapshot_numbers)`), add a catalog entry, run the three commands above.
- Canvas is 1,200 CSS px wide (rendered at 1.5× → 1,800 px). Keep body text ≥ 17 px.
