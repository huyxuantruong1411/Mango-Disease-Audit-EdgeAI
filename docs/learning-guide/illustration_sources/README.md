# Mango-Disease-Audit-EdgeAI — Illustration Pack / Gói hình minh họa

**EN.** 20 new explanatory figures × 2 languages (Vietnamese, English) for the repository `huyxuantruong1411/Mango-Disease-Audit-EdgeAI` and its learning guide. Each figure explains one mechanism step by step with worked numbers (pHash, graph grouping, group split, ROI segmentation, quality gates, LBP, HOG, Block-PCA, temperature scaling/ECE, confidence gate, metrics, canonical pose, CORAL, edge trade-offs, evidence map, code map).
Existing pipeline-generated figures (`results/figures/*`) are **not modified**; the new ones sit beside them.

**VI.** 20 hình minh họa mới × 2 ngôn ngữ (Việt, Anh) cho repo và bộ tài liệu học (learning guide). Mỗi hình giải thích một cơ chế từng bước kèm ví dụ số. Các hình do pipeline sinh ra (`results/figures/*`) được **giữ nguyên**.

## Start here
1. Open `gallery.html` in a browser to preview everything (Vietnamese/English toggle).
2. Give the whole folder to the integration agent and tell it to read **`AGENT_BRIEF.md`** first.
3. Decisions that only the owner can make (listed in `docs/PROVENANCE_AND_DISCREPANCIES.md`): which result snapshot to show (default v5-locked; alternative v8-rerun renders are in `figures_alt_v8_rerun/`), and whether to correct wording/number issues found in `Fig02`, `Fig08`, `Fig10`.

## Facts about the images
- 1,800 px wide PNG, text ≥ 17 CSS px; editable HTML sources in `src_html/`, regeneration code in `tools/`.
- Leaf pictures are **synthetic**; intermediate maps (pHash, segmentation, MAD, LBP, HOG, canonical pose …) are computed by the repo's real code (`src/mango_edge_cv`, commit `8bab164`).
- Numbers in result charts are read from `data/snapshot_*/Table*.csv` — never typed by hand.

Fonts bundled for reproducible rendering: Inter (SIL Open Font License 1.1) and DejaVu Sans Mono (Bitstream Vera / public-domain-style licence).
