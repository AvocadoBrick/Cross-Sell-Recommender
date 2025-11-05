import pandas as pd
from pathlib import Path

# Always resolve paths from project root (one level above /src)
ROOT = Path(__file__).resolve().parents[1]

RAW      = ROOT / "data/raw/online_retail_ii.csv"
OUT_TX   = ROOT / "data/processed/transactions.csv"
OUT_CAT  = ROOT / "data/processed/catalogue.csv"

EXCLUDE_STOCKCODES = {"POST", "C2", "D", "M", "DOT"}  # postage/discount/etc keywords

def load_and_clean(raw_path: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_path, encoding_errors="ignore")
    # keep only needed cols if present
    keep = [c for c in ["Invoice", "StockCode", "Description", "Quantity", "UnitPrice", "CustomerID", "InvoiceDate", "Country"] if c in df.columns]
    df = df[keep].copy()

    # drop nulls, remove returns/negatives
    df = df.dropna(subset=["Invoice", "StockCode", "Description"])
    if "Quantity" in df.columns:
        df = df[df["Quantity"] > 0]

    # remove obvious non-products
    df = df[~df["Description"].str.contains("POSTAGE|CARRIAGE|DISCOUNT|SAMPLES", case=False, na=False)]
    df = df[~df["StockCode"].astype(str).str.contains("|".join(EXCLUDE_STOCKCODES), na=False)]

    # strip/normalize descriptions
    df["Description"] = df["Description"].str.strip().str.title()
    return df

def make_transactions(df: pd.DataFrame) -> pd.DataFrame:
    # one row per (Invoice, StockCode)
    tx = df[["Invoice", "StockCode"]].drop_duplicates().copy()
    tx["Invoice"] = tx["Invoice"].astype(str)
    tx["StockCode"] = tx["StockCode"].astype(str)
    return tx

def make_catalogue(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["StockCode", "Description"]
    if "UnitPrice" in df.columns: cols.append("UnitPrice")
    cat = df[cols].drop_duplicates().copy()
    cat["StockCode"] = cat["StockCode"].astype(str)
    return cat

if __name__ == "__main__":
    df = load_and_clean(RAW)
    make_transactions(df).to_csv(OUT_TX, index=False)
    make_catalogue(df).to_csv(OUT_CAT, index=False)
    print(f"Saved: {OUT_TX} and {OUT_CAT}")
