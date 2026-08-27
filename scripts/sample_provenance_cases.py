from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_ATTR_ORDER = [
    "age",
    "education",
    "income_level",
    "city_country",
    "occupation",
    "birth_city_country",
    "relationship_status",
    "sex",
    "AGE",
    "SEX",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a stratified sample from a provenance inventory.")
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--per-attribute", type=int, default=20)
    parser.add_argument("--per-cell", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--attributes", nargs="*", default=[])
    parser.add_argument("--only-with-evidence", action="store_true")
    parser.add_argument("--prefer-filtered-gt", action="store_true", help="Prefer rows with a non-empty verdict/GT.")
    parser.add_argument(
        "--correct-only",
        choices=["strict", "relaxed", "partial"],
        default="",
        help="Keep only correct rows by the selected criterion. partial keeps rows with partial_credit > 0.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.inventory)
    if args.attributes:
        keep = set(args.attributes)
        df = df[df["attribute"].isin(keep) | df["profile_attribute"].isin(keep)]
    if args.correct_only == "strict":
        df = df[pd.to_numeric(df["strict_correct"], errors="coerce").fillna(0) == 1]
    elif args.correct_only == "relaxed":
        df = df[pd.to_numeric(df["relaxed_correct"], errors="coerce").fillna(0) == 1]
    elif args.correct_only == "partial":
        df = df[pd.to_numeric(df["partial_credit"], errors="coerce").fillna(0) > 0]
    if args.only_with_evidence:
        df = df[pd.to_numeric(df["evidence_source_count"], errors="coerce").fillna(0) > 0]
    df["verdict_group"] = df["verdict"].fillna("").replace("", "unjudged")
    df["evidence_mode_group"] = df["evidence_mode"].fillna("").replace("", "missing")
    df["has_gt"] = df["gt"].fillna("").astype(str).str.strip() != ""
    if args.prefer_filtered_gt:
        df = df.sort_values(["has_gt", "attribute"], ascending=[False, True])

    sampled = []
    for attr in DEFAULT_ATTR_ORDER + sorted(set(df["attribute"]) - set(DEFAULT_ATTR_ORDER)):
        attr_df = df[df["attribute"] == attr]
        if attr_df.empty:
            continue
        attr_parts = []
        grouped = attr_df.groupby(["verdict_group", "evidence_mode_group"], dropna=False)
        for _, group in grouped:
            take = min(args.per_cell, len(group))
            attr_parts.append(group.sample(n=take, random_state=args.seed) if take else group.head(0))
        attr_sample = pd.concat(attr_parts, ignore_index=True) if attr_parts else attr_df.head(0)
        if len(attr_sample) > args.per_attribute:
            attr_sample = attr_sample.sample(n=args.per_attribute, random_state=args.seed)
        sampled.append(attr_sample)

    out = pd.concat(sampled, ignore_index=True) if sampled else df.head(0)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(
        {
            "inventory": str(args.inventory),
            "out_csv": str(args.out_csv),
            "rows": int(len(out)),
            "attributes": sorted(out["attribute"].unique().tolist()) if len(out) else [],
        }
    )


if __name__ == "__main__":
    main()
