import pandas as pd
from pathlib import Path
from mlxtend.frequent_patterns import apriori, association_rules

ROOT        = Path(__file__).resolve().parents[1]
TX          = ROOT / "data/processed/transactions.csv"
CAT         = ROOT / "data/processed/catalogue.csv"
RULES_OUT   = ROOT / "models/rules.parquet"
ITEMMAP_OUT = ROOT / "models/items.parquet"

MIN_SUPPORT = 0.01      # tune if too few/many rules
MIN_LIFT = 1.1

def build_basket_matrix(tx: pd.DataFrame) -> pd.DataFrame:
    # one-hot (Invoice x StockCode)
    basket = (tx.assign(val=1)
                .pivot_table(index="Invoice", columns="StockCode", values="val", aggfunc="max", fill_value=0))
    return basket.astype("uint8")

if __name__ == "__main__":
    tx = pd.read_csv(TX, dtype=str)
    cat = pd.read_csv(CAT, dtype=str)

    basket = build_basket_matrix(tx)
    freq = apriori(basket, min_support=MIN_SUPPORT, use_colnames=True)
    rules = association_rules(freq, metric="lift", min_threshold=MIN_LIFT)

    # keep only simple (1→1) rules for clean UX
    rules = rules[(rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)].copy()
    rules["antecedent"] = rules["antecedents"].apply(lambda s: next(iter(s)))
    rules["consequent"] = rules["consequents"].apply(lambda s: next(iter(s)))
    rules = rules[["antecedent","consequent","support","confidence","lift"]].sort_values(["lift","confidence"], ascending=False)

    # enrich with names for debugging/plots (not strictly needed at runtime)
    rules = (rules
             .merge(cat[["StockCode","Description"]].rename(columns={"StockCode":"antecedent","Description":"antecedent_name"}), on="antecedent", how="left")
             .merge(cat[["StockCode","Description"]].rename(columns={"StockCode":"consequent","Description":"consequent_name"}), on="consequent", how="left"))

    rules.to_parquet(RULES_OUT, index=False)
    cat.to_parquet(ITEMMAP_OUT, index=False)
    print(f"Saved rules -> {RULES_OUT} and items -> {ITEMMAP_OUT}")
