"""
prepare_hf_dataset.py
Converts the verified 4-model GEO experiment CSVs (N=380) and OpenAI iterative
stacking CSV (N=123) into Hugging Face-ready JSONL datasets:
  1. geo_sft_train.jsonl  -> Supervised Fine-Tuning (predict rank lift, Top-3 lock, & guardrail advice)
  2. geo_dpo_pairs.jsonl  -> Direct Preference Optimization (prefer high-authority concise edits over weak/bloated edits)
"""

import json
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUT_DIR  = os.path.join(os.path.dirname(__file__), "datasets")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_FILES = {
    "Gemini 3.6 Flash":    "geo_experiment_dataset_gemini_flash.csv",
    "Gemini Pro Latest":   "geo_experiment_dataset_gemini_pro.csv",
    "Qwen 3.8 27B":        "geo_experiment_dataset_qwen.csv",
    "OpenAI GPT-OSS-120B": "geo_experiment_dataset_openai_120b.csv",
}

TREATMENT_LABELS = {
    "expert_quote": "Independent Expert Endorsement",
    "stats":        "Verified Lab Statistics",
    "reviews":      "Verified Customer Reviews",
    "spec_table":   "Structured Spec Table",
    "faq":          "FAQ Block",
}

SYSTEM_PROMPT = (
    "You are RankProof, a data-driven Generative Engine Optimization (GEO) advisor. "
    "Given a brand's category, size, baseline AI rank, target AI model, and proposed webpage edit, "
    "predict the expected rank lift, Top-3 likelihood, and give concise FTC-compliant guidance "
    "that avoids over-optimization."
)

# 1. Load & pool all 4 single-edit datasets
frames = []
for model_name, fname in MODEL_FILES.items():
    df = pd.read_csv(os.path.join(DATA_DIR, fname))
    df["model_name"] = model_name
    frames.append(df)

pooled = pd.concat(frames, ignore_index=True)

# 2. Build SFT dataset (instruction -> structured prediction + recommendation)
sft_rows = []
for _, r in pooled.iterrows():
    t_label = TREATMENT_LABELS.get(r["treatment"], r["treatment"])
    before  = round(float(r["avg_rank_before"]), 2)
    after   = round(float(r["avg_rank_after"]), 2)
    lift    = round(float(r["rank_lift"]), 2)
    top3    = "Yes" if after <= 3.0 else "No"

    if r["treatment"] in ("expert_quote", "stats"):
        advice = "High-authority signal. Publish using real, verifiable third-party proof and re-test before adding more blocks."
    elif r["treatment"] == "reviews":
        advice = "Moderate-authority signal. Pair with one expert endorsement or lab benchmark if targeting the strictest AI."
    else:
        advice = "Low-signal formatting edit. Minimal lift on strict AIs; replace with real expert proof or lab stats to avoid page bloat."

    user_msg = (
        f"Evaluate this pre-publish GEO edit:\n"
        f"- Category: {r['category']}\n"
        f"- Brand: {r['target_brand']} ({r['brand_size']})\n"
        f"- Target AI: {r['model_name']}\n"
        f"- Current Baseline Rank: #{before}\n"
        f"- Proposed Edit: {t_label}"
    )
    assistant_msg = (
        f"Predicted Rank After Edit: #{after} (Expected Lift: +{lift} spots)\n"
        f"Likely Top-3 Lock: {top3}\n"
        f"Recommendation: {advice}"
    )
    sft_rows.append({
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    })

# Add iterative stacking cliff examples to SFT so the model learns over-optimization guardrails
stack = pd.read_csv(os.path.join(DATA_DIR, "iterative_stacking_openai.csv"))
stack_agg = (
    stack.groupby(["category", "target_brand", "brand_size", "round", "changes_applied", "words_added"])["rank"]
    .mean()
    .reset_index()
)
for _, r in stack_agg.iterrows():
    rnd = int(r["round"])
    rk  = round(float(r["rank"]), 2)
    w   = int(r["words_added"])
    if rnd <= 2 and rk <= 2.0:
        status = "OPTIMAL SWEET SPOT — Stop here. You reached top rank with minimal text."
    elif rnd >= 4:
        status = "OVER-OPTIMIZATION WARNING — High word count risks promotional/spam penalty. Trim low-signal FAQ/Spec blocks."
    else:
        status = "PROGRESSING — Monitor rank on the strictest AI and stop as soon as you hit #1."

    sft_rows.append({
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Evaluate this stacked GEO edit on OpenAI GPT-OSS-120B:\n"
                f"- Category: {r['category']} | Brand: {r['target_brand']} ({r['brand_size']})\n"
                f"- Round {rnd} Stacked Edits: {r['changes_applied']} (+{w} words)"
            )},
            {"role": "assistant", "content": f"Observed Mean Rank: #{rk}\nGuardrail Status: {status}"},
        ]
    })

sft_path = os.path.join(OUT_DIR, "geo_sft_train.jsonl")
with open(sft_path, "w") as f:
    for row in sft_rows:
        f.write(json.dumps(row) + "\n")

# 3. Build DPO preference pairs (chosen = stronger lift edit, rejected = weaker edit for same brand & model)
dpo_rows = []
for (model_name, category, brand), grp in pooled.groupby(["model_name", "category", "target_brand"]):
    grp_sorted = grp.sort_values("rank_lift", ascending=False)
    best = grp_sorted.iloc[0]
    worst = grp_sorted.iloc[-1]
    if float(best["rank_lift"]) - float(worst["rank_lift"]) >= 1.0:
        prompt = (
            f"A {best['brand_size'].lower()} {category} brand ({brand}) currently ranks "
            f"#{round(float(best['avg_rank_before']), 1)} on {model_name}. "
            f"Which single ~85-word webpage edit should the marketing team prioritize first?"
        )
        chosen = (
            f"Prioritize {TREATMENT_LABELS[best['treatment']]}. In controlled multi-model testing, "
            f"this high-authority edit lifted {brand} by +{round(float(best['rank_lift']), 1)} spots "
            f"(to #{round(float(best['avg_rank_after']), 1)}). Keep it concise and backed by real, FTC-compliant proof."
        )
        rejected = (
            f"Start by adding a {TREATMENT_LABELS[worst['treatment']]} to give the AI more product facts "
            f"and formatting. Even though it only moved {brand} by +{round(float(worst['rank_lift']), 1)} spots, "
            f"adding comprehensive page volume is always safer."
        )
        dpo_rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

dpo_path = os.path.join(OUT_DIR, "geo_dpo_pairs.jsonl")
with open(dpo_path, "w") as f:
    for row in dpo_rows:
        f.write(json.dumps(row) + "\n")

print(f"Created SFT dataset: {sft_path} ({len(sft_rows)} examples)")
print(f"Created DPO dataset: {dpo_path} ({len(dpo_rows)} preference pairs)")
