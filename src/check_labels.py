"""
Day 1: load DravidianCodeMix (Tamil offensive) and check its labels.
Settles DEBT #1. No cleaning, no mapping, no ML.

Put the raw files (train/dev/test, .csv or .tsv) in data/raw/, then run:
    python src/check_labels.py
"""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Labels as written in SPEC 5.2
SPEC_LABELS = {
    "Not_offensive",
    "Offensive_Untargeted",
    "Offensive_Targeted_Insult_Individual",
    "Offensive_Targeted_Insult_Group",
    "Offensive_Targeted_Insult_Other",
    "not-Tamil",
}


def split_name(path):
    name = path.stem.lower()
    for s in ("train", "dev", "val", "test"):
        if s in name:
            return s
    return path.stem


def label_column(df):
    for c in df.columns:
        if str(c).strip().lower() in ("label", "labels", "category"):
            return c
    return df.columns[-1]


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Tamil script in a Windows console
    files = sorted(p for p in RAW.iterdir() if p.suffix.lower() in (".csv", ".tsv", ".txt"))
    if not files:
        sys.exit(f"No .csv/.tsv/.txt files in {RAW}. Download DravidianCodeMix there first.")

    frames = []
    for f in files:
        df = pd.read_csv(f, sep=None, engine="python", encoding="utf-8")
        col = label_column(df)
        print(f"\n=== {f.name} ===  rows={len(df)}  columns={list(df.columns)}  label column={col!r}")
        df = df.rename(columns={col: "label"})
        df["label"] = df["label"].astype(str).str.strip()
        df["split"] = split_name(f)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    print("\n=== Label counts per split ===")
    table = pd.crosstab(data["label"], data["split"], margins=True, margins_name="total")
    print(table.to_string())

    print("\n=== Overall label share ===")
    print((data["label"].value_counts(normalize=True) * 100).round(1).astype(str).add(" %").to_string())

    found = set(data["label"].unique())
    unknown = sorted(found - SPEC_LABELS)
    missing = sorted(SPEC_LABELS - found)
    print("\n=== Compared with SPEC 5.2 ===")
    print("Labels not in SPEC 5.2:", unknown or "none")
    print("SPEC 5.2 labels not found:", missing or "none")

    print("\n=== 20 random rows for hand review (DEBT #1) ===")
    text_cols = [c for c in data.columns if c not in ("label", "split")]
    sample = data.sample(n=min(20, len(data)), random_state=42)
    for _, row in sample.iterrows():
        text = " | ".join(str(row[c]) for c in text_cols)
        print(f"[{row['label']}] {text[:200]}")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "label_counts.csv"
    data.groupby(["split", "label"]).size().reset_index(name="count").to_csv(out, index=False)
    print(f"\nTotal rows: {len(data)}   Saved counts to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
