"""
app.py
Gradio web app ready for deployment on a free Hugging Face Space.
Provides pre-publish GEO rank-lift prediction (trained on the verified 4-model
experiment CSVs) + over-optimization guardrails + FTC real-proof checklist.
"""

import os
import pandas as pd
import gradio as gr
from sklearn.ensemble import RandomForestRegressor

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

MODEL_FILES = {
    "Gemini 3.6 Flash":    "geo_experiment_dataset_gemini_flash.csv",
    "Gemini Pro Latest":   "geo_experiment_dataset_gemini_pro.csv",
    "Qwen 3.8 27B":        "geo_experiment_dataset_qwen.csv",
    "OpenAI GPT-OSS-120B": "geo_experiment_dataset_openai_120b.csv",
}

TREATMENTS = {
    "Expert Endorsement (+82w)": ("expert_quote", 82),
    "Verified Lab Stats (+76w)": ("stats", 76),
    "Verified Buyer Reviews (+95w)": ("reviews", 95),
    "FAQ Block (+85w)": ("faq", 85),
    "Structured Spec Table (+90w)": ("spec_table", 90),
}


def load_and_train():
    frames = []
    for m_name, fname in MODEL_FILES.items():
        path = os.path.join(DATA_DIR, fname)
        if os.path.exists(path):
            d = pd.read_csv(path)
            d["model_name"] = m_name
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    cat_cols = ["treatment", "model_name", "brand_size", "category"]
    num_cols = ["avg_rank_before"]
    X = pd.get_dummies(df[cat_cols + num_cols], columns=cat_cols)
    y = df["rank_lift"]

    rf = RandomForestRegressor(n_estimators=300, max_features=0.5, random_state=42)
    rf.fit(X, y)
    categories = sorted(df["category"].unique().tolist())
    return rf, X.columns.tolist(), categories


RF_MODEL, FEATURE_COLS, CATEGORIES = load_and_train()


def predict_geo(category, brand_size, ai_model, start_rank, selected_edits):
    if not selected_edits:
        return (
            f"#{start_rank:.1f} (Baseline)",
            "0.0 spots",
            "+0 words",
            "Select at least one proof block to simulate pre-publish AI rank lift.",
        )

    total_words = sum(TREATMENTS[e][1] for e in selected_edits)
    edit_codes = [TREATMENTS[e][0] for e in selected_edits]

    # Predict lift for the strongest selected signal via Random Forest
    best_lift = -99.0
    for code in edit_codes:
        row = pd.DataFrame([{
            "treatment": code,
            "model_name": ai_model,
            "brand_size": brand_size,
            "category": category,
            "avg_rank_before": float(start_rank),
        }])
        X_in = pd.get_dummies(row, columns=["treatment", "model_name", "brand_size", "category"])
        X_in = X_in.reindex(columns=FEATURE_COLS, fill_value=0)
        pred = float(RF_MODEL.predict(X_in)[0])
        if pred > best_lift:
            best_lift = pred

    # Apply empirical stacking boost (R2-R3) and over-optimization penalty (R4-R5)
    n = len(edit_codes)
    has_high = any(c in ("expert_quote", "stats") for c in edit_codes)
    if n == 2 and has_high:
        best_lift += 0.55
    elif n == 3 and has_high:
        best_lift += 0.85
    elif n == 4:
        best_lift -= 0.70  # Empirical Round-4 over-optimization penalty
    elif n >= 5:
        best_lift -= 1.80  # Empirical Round-5 cliff (e.g., Acer #1.7 -> #5.3)

    pred_after = max(1.0, min(7.0, float(start_rank) - best_lift))
    actual_lift = float(start_rank) - pred_after

    if n >= 4:
        guardrail = (
            "OVER-OPTIMIZATION RISK: Stacking 4-5 blocks (~330-425w) triggered rank drops on strict AIs "
            "in our study (Acer fell #1.7 -> #5.3). Remove FAQ / Spec Table and stop at 2-3 high-authority proofs."
        )
    elif not has_high:
        guardrail = (
            "LOW-SIGNAL EDIT: FAQs and Spec Tables barely moved strict AIs (+0.3 to +0.5 spots on OpenAI). "
            "Prioritize a real Expert Endorsement or Verified Lab Stats instead."
        )
    elif pred_after <= 2.0:
        guardrail = (
            "OPTIMAL SWEET SPOT: Ready to publish after Legal/FTC verification. "
            "Ensure all quotes, lab stats, and reviews are 100% real and verifiable."
        )
    else:
        guardrail = (
            "CLIMBING: Good lift from high-authority proof. Add one more verified proof block "
            "(e.g., lab stats or verified reviews) and re-test before publishing."
        )

    return (
        f"#{pred_after:.1f}",
        f"{actual_lift:+.1f} spots",
        f"+{total_words} words",
        guardrail,
    )


with gr.Blocks(title="RankProof — Pre-Publish GEO Advisor", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# RankProof — Pre-Publish AI Recommendation Advisor\n"
        "Powered by **503 controlled LLM experiments** across 4 AI models (Gemini Flash, Gemini Pro, Qwen 27B, OpenAI `gpt-oss-120b`).\n"
        "**Say less. Prove more.** Test how webpage proof blocks move AI recommendations before going live."
    )
    with gr.Row():
        with gr.Column():
            cat = gr.Dropdown(CATEGORIES, value="Smartwatches", label="Product Category")
            size = gr.Radio(["Big", "Smaller"], value="Smaller", label="Brand Size (Note: p = 0.58, size didn't block lift)")
            model = gr.Dropdown(list(MODEL_FILES.keys()), value="OpenAI GPT-OSS-120B", label="Target AI Model (Write for the strictest AI)")
            start = gr.Slider(2.0, 7.0, value=6.0, step=0.5, label="Current Baseline AI Rank (1 = best, 7 = worst)")
            edits = gr.CheckboxGroup(
                list(TREATMENTS.keys()),
                value=["Expert Endorsement (+82w)", "Verified Lab Stats (+76w)"],
                label="Proposed Pre-Publish Proof Blocks",
            )
            btn = gr.Button("Simulate Pre-Publish Rank", variant="primary")
        with gr.Column():
            out_rank = gr.Textbox(label="Predicted AI Rank After Edit")
            out_lift = gr.Textbox(label="Predicted Rank Lift")
            out_words = gr.Textbox(label="Added Page Length")
            out_guard = gr.Textbox(label="Over-Optimization & FTC Guardrail", lines=4)

    btn.click(predict_geo, inputs=[cat, size, model, start, edits], outputs=[out_rank, out_lift, out_words, out_guard])

if __name__ == "__main__":
    demo.launch()
