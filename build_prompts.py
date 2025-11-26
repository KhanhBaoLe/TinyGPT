import os
import json
import pandas as pd
from tqdm import tqdm

# Import the class we implemented
from HouseItems import HouseItems

# Path to train.csv in workspace (adjust if different)
CANDIDATE_PATHS = [
    "kagglehub/datasets/abidali567/predict-house-prices/versions/1/train.csv",
    "kagglehub/datasets/abidali567/predict-house-prices/train.csv",
    "train.csv",
]

train_path = None
for p in CANDIDATE_PATHS:
    if os.path.exists(p):
        train_path = p
        break

if train_path is None:
    raise FileNotFoundError("Could not find train.csv in expected locations. Update CANDIDATE_PATHS in this script.")

print(f"Loading data from: {train_path}")

df = pd.read_csv(train_path)
print(f"Total rows in CSV: {len(df):,}")

# Filter valid prices
filtered = df[df["SalePrice"].notna() & (df["SalePrice"] > 0)].copy()
print(f"Rows with valid SalePrice: {len(filtered):,}")

out_path = "train_prompts.jsonl"
count = 0
included = 0

with open(out_path, "w", encoding="utf-8") as fout:
    for _, row in tqdm(filtered.iterrows(), total=len(filtered)):
        count += 1
        try:
            price = int(row["SalePrice"])
        except Exception:
            continue
        data = row.to_dict()
        # Build HouseItems instance
        try:
            h = HouseItems(data, price)
        except Exception as e:
            # If tokenizer or other errors occur, log and continue
            print(f"Skipping row Id={data.get('Id')} due to error: {e}")
            continue
        if h.include:
            included += 1
            entry = {
                "Id": data.get("Id"),
                "prompt": h.prompt,
                "price": round(h.price),
                "token_count": h.token_count,
            }
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")

print(f"Processed rows: {count:,}")
print(f"Included prompts: {included:,}")
print(f"Saved prompts to: {os.path.abspath(out_path)}")
