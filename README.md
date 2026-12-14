# RankProof: Decoding & Optimizing AI Product Recommendations (GEO)

**Say less. Prove more.** A controlled multi-model machine learning study and interactive pre-publish optimization studio investigating **Generative Engine Optimization (GEO)** — how webpage content changes move brands up in AI chatbot product recommendations.

> **Live Interactive Demo (GitHub Pages):** Open [`docs/index.html`](docs/index.html) locally — or enable GitHub Pages (`/docs`) to launch **RankProof** live at `https://arushisi.github.io/GEO/`

---

## Executive Summary

With **over 60% of searches ending without a click** (SparkToro / Similarweb) and shoppers increasingly asking AI chatbots what to buy, brand visibility is shifting from **SEO** (ranking blue links) to **GEO** (being recommended inside the AI answer).

We scraped **70 real brand product pages** across **10 shopping categories** and ran **503 controlled experiments** across **4 LLMs from 3 AI labs** (`gemini-3.6-flash`, `gemini-pro-latest`, `qwen/qwen3.8-27b`, and `openai/gpt-oss-120b`), then built ML models and an interactive pre-publish testing tool (**RankProof**).

### Key Non-Obvious Findings
1. **Authority beats volume:** AIs reward *who vouches for a brand*, not how many product facts a page lists. Short **expert endorsements** (`+3.4` to `+4.9` rank lift) and **verifiable lab stats** (`+2.7` to `+4.8`) beat long **FAQs** and **spec tables** (`+0.3` to `+0.5` on `gpt-oss-120b`) across all 4 models (**Spearman ρ = 0.90–1.00**, all ANOVAs **p < 0.001**).
2. **Optimize for the strictest AI:** Models from the same lab behaved nearly identically (Gemini Flash ≈ Gemini Pro), while `openai/gpt-oss-120b` was the toughest judge. Content that wins on the strictest model wins everywhere.
3. **Brand size didn't matter — certified leaders did:** Smaller challenger brands gained just as much lift as household giants (**p = 0.58** controlling for starting rank and model). What slowed brands down was facing leaders backed by existing certifications & awards (e.g., **Mattresses** `+2.19`, `28%` Top-3 vs. **Running Shoes** `+4.02`, `82%` Top-3).
4. **Over-optimization backfires:** In our iterative stacking experiment on `gpt-oss-120b` (`N = 123` runs across 20 brands), **14 of 20 brands** hit `#1` within just **2 edits (~160 words)** and **19 of 20** eventually reached `#1`. Adding extra low-signal blocks caused average rank to peak at **Round 3 (`#1.39`)** and crash by **Round 5 (`#5.33`)** — e.g., **Acer** climbed to `#1.7`, then dropped to `#3.0` and `#5.3`.
5. **AI Trust Gap & FTC Risk:** All 4 AIs trusted standardized synthetic claims without verifying them — exposing a real AI vulnerability. Because the **FTC bans fake reviews and testimonials**, the only durable strategy is publishing **real, verifiable proof** early before GEO becomes table stakes.

---

## Experimental Results

### 1. Cross-Model Rank Lift & Top-3 Lock Rate (`N = 380` Single-Edit Runs)

| Content Intervention | Gemini Flash (`N=80`) | Gemini Pro (`N=100`) | Qwen 27B (`N=100`) | OpenAI `gpt-oss-120b` (`N=100`) |
| :--- | :---: | :---: | :---: | :---: |
| **Expert Endorsement** | **+4.92** (100% Top-3) | **+4.82** (95%) | **+4.18** (95%) | **+3.39** (60%) |
| **Verified Lab Stats** | **+4.78** (100% Top-3) | **+4.50** (85%) | **+3.93** (80%) | **+2.65** (35%) |
| **Customer Reviews** | +4.13 (81%) | +4.10 (80%) | +2.83 (50%) | +1.34 (15%) |
| **Spec Table** | +2.92 (50%) | +2.63 (45%) | +2.03 (40%) | +0.34 (10%) |
| **FAQ Block** | +2.10 (25%) | +2.13 (25%) | +1.13 (15%) | +0.47 (15%) |

![4-Model Heatmap and Top-3 Lock Rate](figures/fig1_4model_heatmap_and_top3.png)

### 2. Iterative Stacking & The Over-Optimization Cliff (`N = 123` Runs on `gpt-oss-120b`)

![OpenAI Iterative Stacking Cliff](figures/fig2_openai_stacking_cliff.png)

---

## Machine Learning & Statistical Validation

- **Experimental Controls:** Shuffled brand order on every run (**zero position bias**, `p = 0.06–0.74` across all 4 AIs), standardized edit lengths (`74–105` words), and repeated trials per brand × edit.
- **Predicting Rank Lift (Regression, `N = 380`):**
  - **Random Forest Regressor (500 trees):** `5-Fold CV R² = 0.69`, `RMSE = 1.06` rank places, and **`GroupKFold (Unseen Brands) R² = 0.59`** — proving generalization to brand-new, unseen brands without brand leakage.
  - **Pooled OLS & RidgeCV:** `OLS R² = 0.705` (`F = 42.86, p = 2.29 × 10⁻⁸²`), `RidgeCV Test R² = 0.724` (`RMSE = 1.022`); starting rank coefficient `+0.535`, brand size not significant (`p = 0.58`).
- **Predicting Top-3 Lock (Classification):**
  - **Logistic Regression:** `5-Fold CV ROC-AUC = 0.880` (vs. Random Forest `0.830`).
- **Marketer Playbook & Category Segmentation:**
  - **CART Decision Tree** for readable if-then rules + **K-Means / Hierarchical Clustering** separating high-mobility categories from certified leader categories.

![ROC-AUC and Feature Importance](figures/fig3_roc_and_rf_importance.png)

---

## Product Prototype: RankProof Studio (`docs/`)

To translate research into a real product workflow, we built **RankProof** — a zero-dependency interactive pre-publish studio backed by our verified experiment datasets:
- **Interactive Studio ([`docs/index.html`](docs/index.html)):** Switch across 4 real brands (**Garmin Venu® 4**, **JanSport Big Student**, **Keurig K-Elite®**, and **Acer Swift Go 14**), toggle proof blocks, simulate 4-model ranks in real time, and trigger live **over-optimization guardrails** (watching Acer drop `#1.7 → #5.3`).
- **Native Brand Page Showcases:** [`docs/garmin-showcase.html`](docs/garmin-showcase.html) and [`docs/jansport-showcase.html`](docs/jansport-showcase.html) showing before/after product pages with `+86` words of verified proof.

---

## Phase 2 Extension: Hugging Face LLM Fine-Tuning (`huggingface/`)

To move from experimental benchmarks to an automated, FTC-safe production pipeline, Phase 2 extends this repo with:
1. **GEO Lift & Over-Optimization Dataset Builder** — Converts the 503 multi-model runs into structured JSONL instruction/preference pairs ready for Hugging Face Hub.
2. **LoRA / DPO Fine-Tuning Pipeline** — Fine-tunes a compact open-weight model (`Qwen2.5-3B/7B-Instruct` or `Llama-3.2-3B`) to:
   - Score draft product pages for predicted AI rank lift & over-optimization risk in milliseconds.
   - Generate concise, **strictly grounded** proof blocks from real company lab stats, awards, and verified reviews (zero fabricated claims).
3. **Interactive Hugging Face Space (Gradio)** — Deployable live demo app.

---

## Repository Structure

```text
rankproof-geo/
├── data/                              # Verified 4-model experiment CSVs (N=380) + stacking (N=123)
├── notebooks/
│   ├── 01_multi_model_geo_analysis.ipynb   # Full statistical & ML analysis notebook
│   ├── 02_data_collection_groq.ipynb       # Reproducible Groq API runner (OpenAI gpt-oss & Qwen)
│   └── 03_iterative_climb_to_1_gptoss.ipynb # Experiment 2: Iterative Climb-to-#1 stacking & cliff test
├── figures/                           # Publication-ready charts (PNG)
├── docs/                              # GitHub Pages live demo (RankProof Studio + brand showcases)
├── huggingface/                       # Phase 2: HF dataset prep, LoRA fine-tuning & Gradio Space
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/Arushisi/GEO.git
cd GEO
pip install -r requirements.txt

# Open the interactive RankProof Studio locally
open docs/index.html
```

---

## Author & Context
Built by **Arushi Singh** (UW Foster School of Business — MSIS) as an end-to-end applied ML & AI product initiative bridging causal experimentation, LLM evaluation, and pre-publish product design.
