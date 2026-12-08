# AGENT BRIEF — integrate the illustration pack into `huyxuantruong1411/Mango-Disease-Audit-EdgeAI`

Read this file completely first. Then read, in this order: `docs/PROVENANCE_AND_DISCREPANCIES.md`, `docs/EXISTING_FIGURES_AUDIT.md`, `docs/FIGURE_CATALOG.md`, `docs/PLACEMENT_AND_SNIPPETS.md`, `docs/REGENERATE.md`.
Pack prepared against repo commit `8bab164c567e1ae4c53c380e6102777507df44cb` (2026-11-13). If the branch has moved, re-verify anything you rely on (see §6).

## 1. Mission

The repository owner wants (a) clearer, more visual illustrations of the pipeline, algorithms and theory, and (b) illustrations for the beginner-friendly bilingual **learning guide** (`docs/learning-guide/`, Vietnamese + English).
This pack contains **20 new figures × 2 languages (VI/EN)** — PNG exports + editable HTML sources + the Python code that regenerates them — plus ready-to-paste Markdown snippets.

**Figures that the repository already generates from the pipeline (`results/figures/Fig01…Fig16`, `Figure1…7`) are good data-driven artefacts and must be left untouched.** The new figures complement them: they explain *mechanisms* with worked numeric examples, which the existing figures (mostly text cards and result plots) do not.

## 2. Hard rules (do not violate)

1. **Documentation-only change.** Do not modify `src/`, `scripts/`, `notebooks/`, `tests/`, `results/`, `paper/`, `configs/`. Do not delete or overwrite any existing figure, table or notebook.
2. **Never edit a research number.** If a number in the repo disagrees with another number, record it in the discrepancy list; do not "fix" it (see `docs/PROVENANCE_AND_DISCREPANCIES.md`).
3. **Keep the terminology policy** from `docs/learning-guide/README.md` (classification, not detection; heuristic segmentation, not a trained network; handcrafted features + classical ML, not an end-to-end CNN; zero-shot ≠ CORAL which is transductive; the confidence gate is not a guarantee and not open-set detection).
4. **The leaf pictures in the new figures are synthetic** (procedurally drawn; the intermediate maps are computed by the real repo code). Never describe them as MangoLeafBD/MLDID images. Every figure footer already says so — do not crop footers.
5. Keep VI and EN parallel: same figure IDs, same file names, same chapter placement.
6. Use **PNG** in Markdown (GitHub renders them identically everywhere). HTML sources are the editable masters; the old guide's SVG approach is not used for these figures because SVG text depends on viewer fonts.

## 3. Pack contents

```
AGENT_BRIEF.md                 <- this file
README.md                      <- human overview
MANIFEST.json                  <- machine-readable list: id, file, chapter, replaces, captions, alt text, md5
gallery.html                   <- quick visual preview (open in a browser)
figures/{vi,en}/F01…F20.png    <- DEFAULT set (numbers = v5-locked snapshot, matches the repo README/tables)
figures_alt_v8_rerun/{vi,en}/  <- ALTERNATIVE renders of the 10 numeric figures using the re-run CSVs (v8-rerun)
src_html/                      <- editable HTML sources (+ assets/ computed intermediate images, fonts/)
tools/                         <- assets.py, build.py, lib.py, figs_*.py, catalog.py, make_docs.py, compare_snapshots.py
data/snapshot_v5_locked/       <- Table1…8 CSV copied from the repo (results/tables @ 8bab164)
data/snapshot_v8_rerun/        <- Table1…7 CSV supplied by the owner (re-run; differs in 92 cells)
snippets/{vi,en}/              <- per-chapter Markdown blocks with idempotent BEGIN/END markers
snippets/ROOT_README_SECTION.{vi,en}.md
docs/                          <- FIGURE_CATALOG, EXISTING_FIGURES_AUDIT, PROVENANCE_AND_DISCREPANCIES, PLACEMENT_AND_SNIPPETS, REGENERATE, SNAPSHOT_DIFF.csv
```

## 4. Procedure

**Phase 0 — orient (read-only).** `git log -1`; confirm `docs/learning-guide/` exists with `vi/`, `en/`, `assets/{vi,en}/`, `make_diagrams.py`. If it does not exist, create `docs/learning-guide/` and use the same layout; tell the owner. Confirm `results/tables/Table*.csv` still equals `data/snapshot_v5_locked/` (`diff -r`). If they differ, stop and report: the default figures would then show stale numbers.

**Phase 1 — copy assets.**
- `figures/vi/*.png` → `docs/learning-guide/assets/vi/` ; `figures/en/*.png` → `docs/learning-guide/assets/en/` (keep file names `F##_slug.png`).
- Everything else (`src_html/`, `tools/`, `data/`, `figures_alt_v8_rerun/`, `MANIFEST.json`, `gallery.html`, `docs/`) → `docs/learning-guide/illustration_sources/` (preserve sub-folders). Fix `gallery.html` image paths or omit it.
- Do **not** commit `__pycache__`, `.html` files for `*.v8_rerun.*` unless you also keep `figures_alt_v8_rerun/`.

**Phase 2 — learning guide chapters.** For each chapter, open `snippets/<lang>/<chapter>.md` and insert each block (between `<!-- BEGIN illustration Fxx -->` and `<!-- END … -->`) at the position described in `docs/PLACEMENT_AND_SNIPPETS.md` (after the section it illustrates, never in the middle of a list or table). Keep markers so a later run can replace blocks idempotently.
The six figures F01, F05, F07, F08, F14, F17 **replace** the old SVG diagrams `01_architecture.svg … 06_domain_shift.svg`: change the Markdown reference from the SVG to the new PNG. Keep the old SVG files in the repo (move to `assets/legacy_svg/` with `git mv` only if the owner agrees); mark `make_diagrams.py` as legacy in `docs/learning-guide/README.md` (do not delete it).

**Phase 3 — root README and docs.** Insert `snippets/ROOT_README_SECTION.en.md` (and the `.vi.md` version if the README is bilingual or has a Vietnamese section) as a *new short section*, e.g. just before the repository-structure section. Do not replace the abstract, results tables or existing figures. Add the extra placements listed in `docs/FIGURE_CATALOG.md` ("also: …") to `docs/DATASET_PREPARATION.md` and `docs/METHODOLOGY_AND_MATH.md` as one image + caption each, at the matching section. Add a "Illustrations" paragraph to `docs/learning-guide/README.md` linking `illustration_sources/docs/FIGURE_CATALOG.md`.

**Phase 4 — numbers: choose a snapshot.** Default = `figures/` (v5-locked = what the repo README, `results/tables`, `docs/EXPERIMENTAL_RESULTS_V5.md` and `verify_locked_results.py` use). The ten figures F01, F02, F04, F07, F12, F13, F14, F17, F18, F19 print table values; their v8-rerun twins are in `figures_alt_v8_rerun/`. **Do not switch to the alternative set on your own.** Surface the choice to the owner in your report (see §7) because the two snapshots disagree on latency ranking and on canonical-pose accuracy.

**Phase 5 — existing-figure issues (propose, do not apply).** `docs/EXISTING_FIGURES_AUDIT.md` lists wording/number problems found in `Fig02`, `Fig08`, `Fig10` (e.g. "63 AC coefficients" vs 49 in code; hyper-parameters in Fig10 that differ from `models.py` and the v5 notebook; the word "Guarantee"). Open an issue or write `docs/KNOWN_ISSUES.md` listing them. Fix the text in `scripts/render_publication_diagrams.py` **only if the owner approves**, and then regenerate only the affected figures.

**Phase 6 — verify.** Run the checklist in §5, then commit on a branch (e.g. `docs/illustration-pack`) with message `docs: add 20 bilingual illustrations for learning guide (synthetic leaves, v5-locked numbers)`. Open a PR rather than pushing to `main` unless instructed otherwise.

## 5. Acceptance checklist

- [ ] `git diff --stat` touches only `docs/`, `README.md` (new section only), and the new `docs/learning-guide/assets/**` / `illustration_sources/**`.
- [ ] 40 PNGs (20 × vi/en) are present under `docs/learning-guide/assets/{vi,en}/` and every Markdown image link resolves (run a link checker or `grep -o '!\[[^]]*\]([^)]*)'` + `test -f`).
- [ ] Each chapter in `vi/` and `en/` has the same figure IDs in the same order.
- [ ] Old SVG references for F01/F05/F07/F08/F14/F17 are replaced; no broken link to a removed file.
- [ ] No sentence next to a figure over-claims (re-read the caption: "in-domain", "zero-shot", "transductive", "not a guarantee").
- [ ] `results/tables`, `src`, `notebooks`, `scripts`, `tests` unchanged (`git diff --quiet -- src scripts notebooks tests results paper configs`).
- [ ] `docs/KNOWN_ISSUES.md` (or an issue) lists the discrepancies in `docs/PROVENANCE_AND_DISCREPANCIES.md`.
- [ ] Optional: `python docs/learning-guide/illustration_sources/tools/build.py --only F01 --outdir /tmp/x` reproduces a PNG (needs Playwright + Chromium).

## 6. Things to re-verify on the current branch before trusting the pack

1. `audit.compute_phash_and_hsv_signature`: median taken over `dct[1:,1:]` (49 coefficients) and 64 bits compared — F03 depends on it.
2. `audit.build_audited_manifest`: thresholds Hamming ≤ 6 OR cosine ≥ 0.992; `StratifiedGroupKFold(5)`; fold 0 → test, fold 1 → val, folds 2–4 → train — F03/F04/F05.
3. `preprocessing.segment_plant_organ_roi` constants (0.60·S + 1.25·chroma; kernel 7×7; area 4–92%) — F06. `apply_adaptive_quality_preprocessing` thresholds (σ̂ 5.5/10; glare V>238 & S<38, ratio 0.3–22%; contrast std<38 or span<132; CLAHE 1.55) — F07.
4. `features.py` dims (52/57/28/45/7/50/1764) — F08–F11. `models.BlockPCACompressor` (64 PCs, γ=0.45), ensemble weights 0.55/0.30/0.15 and blend 0.30/0.70, τ=0.65, T grid 0.25–4 (61 values) — F12–F14.
If any constant differs, regenerate the affected figure after editing `tools/figs_*.py`, or flag it.

## 7. Report back to the owner (template)

1. What was copied/changed (file list, counts). 2. Snapshot decision needed: v5-locked (default) vs v8-rerun, with the 3 most visible differences (Table 6 latency ranking; Table 7 canonical-pose accuracy; ResNet50 external accuracy). 3. Discrepancies found/confirmed. 4. Link-check result. 5. Anything you could not verify.
