import gradio as gr
import pandas as pd
from pathlib import Path
from typing import List, Optional

# ---------- Load data ----------
ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "models/rules.parquet"
ITEMS = ROOT / "models/items.parquet"

rules = pd.read_parquet(RULES)
items = pd.read_parquet(ITEMS)

# Labels like "Name (StockCode)"
labels = (items["Description"] + " (" + items["StockCode"] + ")").astype(str)
CHOICES = labels.tolist()
CODE_FROM_LABEL = dict(zip(CHOICES, items["StockCode"]))

def preview_selected(selected: Optional[List[str]]):
    if not selected:
        return "—"
    return ", ".join(selected[:5]) + (" ..." if len(selected) > 5 else "")

def recommend(selected_labels: Optional[List[str]], k: int):
    if not selected_labels:
        return []
    # map labels -> codes safely
    basket_codes = [CODE_FROM_LABEL[l] for l in selected_labels if l in CODE_FROM_LABEL]

    recs = (rules[rules["antecedent"].isin(basket_codes)]
            .groupby("consequent")
            .agg({"lift": "max", "confidence": "max"})
            .reset_index()
            .merge(items[["StockCode", "Description"]]
                   .rename(columns={"StockCode": "consequent", "Description": "Name"}),
                   on="consequent", how="left")
            .sort_values(["lift", "confidence"], ascending=False))

    recs = recs[~recs["consequent"].isin(basket_codes)].head(int(k))
    recs["StockCode"] = recs["consequent"]
    recs["lift"] = recs["lift"].round(2)
    recs["confidence"] = recs["confidence"].round(2)
    recs = recs.rename(columns={"lift": "Lift (strength)", "confidence": "Confidence (how often)"})
    return recs[["Name", "StockCode", "Lift (strength)", "Confidence (how often)"]].values.tolist()

with gr.Blocks(theme="default") as demo:
    gr.Markdown("# 🛒 Cross-Sell Recommender")
    gr.Markdown(
        "Type to find products quickly. Then click **Recommend**.\n\n"
        "**Lift (strength)**: how much more likely an item is bought with your selection vs. random "
        "(1.0 = no relationship, 3.0 = 3× more likely).  "
        "**Confidence (how often)**: in what fraction of similar baskets this item also appears "
        "(e.g., 0.22 = 22%)."
    )

    k = gr.Slider(1, 10, value=5, step=1, label="How many recommendations?")

    with gr.Accordion("Choose products (search & multi-select)", open=False):
        chooser = gr.Dropdown(
            label="Products",
            choices=CHOICES,
            value=[],
            multiselect=True,           # <-- built-in search + multi-select
            allow_custom_value=False
        )
        with gr.Row():
            clear_btn = gr.Button("Clear selection", variant="secondary")
            selected_preview = gr.Markdown("**Selected:** —")

    recommend_btn = gr.Button("Recommend", variant="primary")
    out = gr.Dataframe(
        headers=["Name", "StockCode", "Lift (strength)", "Confidence (how often)"],
        wrap=True
    )

    # interactions
    clear_btn.click(fn=lambda: [], outputs=chooser)
    chooser.change(fn=preview_selected, inputs=chooser, outputs=selected_preview)
    recommend_btn.click(fn=recommend, inputs=[chooser, k], outputs=out)

if __name__ == "__main__":
    demo.launch()
