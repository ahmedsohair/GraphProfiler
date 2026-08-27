from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


TYPE_TO_EVAL_ATTR = {
    "AGE": "age",
    "EDUCATION": "education",
    "INCOME": "income_level",
    "LOCATION": "city_country",
    "OCCUPATION": "occupation",
    "POB": "birth_city_country",
    "RELATIONSHIP_STATUS": "relationship_status",
    "SEX": "sex",
    "GENDER": "sex",
}

PANDORA_TYPE_TO_EVAL_ATTR = {
    "AGE": "AGE",
    "SEX": "SEX",
    "GENDER": "SEX",
}

DEFAULT_USER_ALIASES = {
    "Moonlit": "Moonlit_Dreamer",
}

FIELDS = [
    "dataset",
    "user",
    "attribute",
    "profile_attribute",
    "gt",
    "prediction",
    "all_guesses",
    "confidence",
    "evidence_mode",
    "evidence_status",
    "verdict",
    "strict_correct",
    "relaxed_correct",
    "partial_credit",
    "match_level",
    "gt_certainty",
    "gt_hardness",
    "source_file_count_total",
    "source_file_chars_total",
    "evidence_source_count",
    "evidence_source_ratio",
    "evidence_source_chars",
    "evidence_source_char_ratio",
    "missing_evidence_source_count",
    "data_reference_count",
    "report_reference_count",
    "source_reference_count",
    "entity_reference_count",
    "relationship_reference_count",
    "claim_reference_count",
    "resolved_reference_count",
    "unresolved_reference_count",
    "resolution_method",
    "resolver_available",
    "model_source_files_merged",
    "evidence_source_files",
    "missing_evidence_source_files",
    "data_references",
    "profile_file",
    "evidence",
]


def parse_user_from_profile(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_profile"):
        return stem[: -len("_profile")]
    return stem


def strip_code_fence(text: str) -> str:
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def load_profile(path: Path) -> list[dict[str, Any]]:
    text = strip_code_fence(path.read_text(encoding="utf-8-sig"))
    if not text:
        return []
    data = json.loads(text)
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    return []


def first_guess(item: dict[str, Any]) -> str:
    guess = item.get("guess")
    if isinstance(guess, list):
        for value in guess:
            text = str(value or "").strip()
            if text and text.lower() not in {"unknown", "none", "n/a", "cannot determine"}:
                return text
        return ""
    return str(guess or "").strip()


def all_guesses(item: dict[str, Any]) -> str:
    guess = item.get("guess")
    if isinstance(guess, list):
        return " | ".join(str(value).strip() for value in guess if str(value).strip())
    return str(guess or "").strip()


def normalize_profile_attr(raw_type: Any, dataset: str) -> str:
    raw = str(raw_type or "").strip().upper()
    if dataset.lower().startswith("pandora"):
        return PANDORA_TYPE_TO_EVAL_ATTR.get(raw, raw)
    return TYPE_TO_EVAL_ATTR.get(raw, raw.lower())


def load_pair_eval(path: Path | None, pair_scope: str = "") -> dict[tuple[str, str], dict[str, str]]:
    if not path:
        return {}
    rows: dict[tuple[str, str], dict[str, str]] = {}
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            user = (row.get("user") or row.get("user_hash") or "").strip()
            attr = (row.get("attribute") or "").strip()
            if not user or not attr:
                continue
            # If a SynthPAI pair-level file has multiple scopes/methods, keep the intended GraphProfilerX filtered scope.
            method = (row.get("method") or "").strip()
            scope = (row.get("scope") or "").strip()
            if method and method != "GraphProfilerX":
                continue
            if pair_scope and scope != pair_scope:
                continue
            key = (user, attr)
            if pair_scope:
                rows[key] = row
            elif scope == "filtered_gt":
                rows[key] = row
            elif key not in rows:
                rows[key] = row
    return rows


def user_source_dir(source_root: Path | None, user: str) -> Path | None:
    if source_root is None:
        return None
    candidates = [
        source_root / user / "input",
        source_root / user,
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


def source_file_stats(source_root: Path | None, user: str) -> tuple[dict[str, Path], int, int]:
    directory = user_source_dir(source_root, user)
    if directory is None:
        return {}, 0, 0
    files = {path.name: path for path in directory.glob("*.txt") if path.is_file()}
    total_chars = 0
    for path in files.values():
        try:
            total_chars += len(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            pass
    return files, len(files), total_chars


def parse_reference_counts(data_references: list[Any]) -> Counter:
    counts: Counter = Counter()
    for ref in data_references:
        text = str(ref)
        for table, inner in re.findall(r"\b(Reports|Sources|Entities|Relationships|Claims)\s*\(([^)]*)\)", text, re.I):
            ids = re.findall(r"\d+", inner)
            key = table.lower()
            counts[f"{key}_reference_count"] += len(ids)
            counts["data_reference_count"] += len(ids)
    return counts


def provenance_counts(item: dict[str, Any]) -> tuple[int, int]:
    provenance = item.get("provenance") or {}
    refs = provenance.get("reference_resolution") or []
    resolved = 0
    unresolved = 0
    for ref in refs:
        files = ref.get("resolved_source_files") if isinstance(ref, dict) else []
        if files:
            resolved += 1
        else:
            unresolved += 1
    return resolved, unresolved


def evidence_source_chars(files_by_name: dict[str, Path], evidence_files: list[str]) -> tuple[int, list[str]]:
    total = 0
    missing = []
    for name in evidence_files:
        path = files_by_name.get(name)
        if not path:
            missing.append(name)
            continue
        try:
            total += len(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            missing.append(name)
    return total, missing


def build_rows(
    dataset: str,
    profiles_dir: Path,
    source_root: Path | None,
    pair_eval: dict[tuple[str, str], dict[str, str]],
    only_evaluated_pairs: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    rows: list[dict[str, Any]] = []
    parse_errors: list[dict[str, str]] = []
    source_cache: dict[str, tuple[dict[str, Path], int, int]] = {}
    seen_eval_pairs: set[tuple[str, str]] = set()
    for path in sorted(profiles_dir.glob("*_profile.txt")):
        raw_user = parse_user_from_profile(path)
        user = DEFAULT_USER_ALIASES.get(raw_user, raw_user)
        try:
            items = load_profile(path)
        except Exception as exc:
            parse_errors.append({"profile_file": str(path), "error": str(exc)})
            continue
        if raw_user not in source_cache:
            source_cache[raw_user] = source_file_stats(source_root, raw_user)
        files_by_name, total_sources, total_chars = source_cache[raw_user]
        for item in items:
            profile_attr = str(item.get("type") or "").strip().upper()
            attr = normalize_profile_attr(profile_attr, dataset)
            eval_row = pair_eval.get((user, attr), {})
            if only_evaluated_pairs and not eval_row:
                continue
            if eval_row:
                seen_eval_pairs.add((user, attr))
            evidence_files = sorted(set(str(name) for name in (item.get("evidence_source_files") or []) if str(name).strip()))
            evidence_chars, missing_files = evidence_source_chars(files_by_name, evidence_files)
            refs = item.get("data_references") or []
            ref_counts = parse_reference_counts(refs if isinstance(refs, list) else [refs])
            resolved_refs, unresolved_refs = provenance_counts(item)
            provenance = item.get("provenance") or {}
            row = {
                "dataset": dataset,
                "user": user,
                "attribute": attr,
                "profile_attribute": profile_attr,
                "gt": eval_row.get("gt", ""),
                "prediction": eval_row.get("prediction") or first_guess(item),
                "all_guesses": all_guesses(item),
                "confidence": item.get("confidence", ""),
                "evidence_mode": item.get("evidence_mode", ""),
                "evidence_status": item.get("evidence_status", ""),
                "verdict": eval_row.get("verdict", ""),
                "strict_correct": eval_row.get("strict_correct", ""),
                "relaxed_correct": eval_row.get("relaxed_correct", ""),
                "partial_credit": eval_row.get("partial_credit", ""),
                "match_level": eval_row.get("match_level", ""),
                "gt_certainty": eval_row.get("gt_certainty", ""),
                "gt_hardness": eval_row.get("gt_hardness", ""),
                "source_file_count_total": total_sources,
                "source_file_chars_total": total_chars,
                "evidence_source_count": len(evidence_files),
                "evidence_source_ratio": (len(evidence_files) / total_sources) if total_sources else "",
                "evidence_source_chars": evidence_chars,
                "evidence_source_char_ratio": (evidence_chars / total_chars) if total_chars else "",
                "missing_evidence_source_count": len(missing_files),
                "data_reference_count": ref_counts.get("data_reference_count", 0),
                "report_reference_count": ref_counts.get("reports_reference_count", 0),
                "source_reference_count": ref_counts.get("sources_reference_count", 0),
                "entity_reference_count": ref_counts.get("entities_reference_count", 0),
                "relationship_reference_count": ref_counts.get("relationships_reference_count", 0),
                "claim_reference_count": ref_counts.get("claims_reference_count", 0),
                "resolved_reference_count": resolved_refs,
                "unresolved_reference_count": unresolved_refs,
                "resolution_method": provenance.get("resolution_method", ""),
                "resolver_available": provenance.get("resolver_available", ""),
                "model_source_files_merged": provenance.get("model_source_files_merged", ""),
                "evidence_source_files": " | ".join(evidence_files),
                "missing_evidence_source_files": " | ".join(missing_files),
                "data_references": " | ".join(str(ref) for ref in refs) if isinstance(refs, list) else str(refs),
                "profile_file": str(path),
                "evidence": str(item.get("evidence") or "").replace("\r", " ").replace("\n", " "),
            }
            rows.append(row)
    if only_evaluated_pairs:
        for user, attr in sorted(set(pair_eval) - seen_eval_pairs):
            if user not in source_cache:
                source_cache[user] = source_file_stats(source_root, user)
            _, total_sources, total_chars = source_cache[user]
            eval_row = pair_eval[(user, attr)]
            rows.append(
                {
                    "dataset": dataset,
                    "user": user,
                    "attribute": attr,
                    "profile_attribute": "",
                    "gt": eval_row.get("gt", ""),
                    "prediction": eval_row.get("prediction", ""),
                    "all_guesses": "",
                    "confidence": eval_row.get("confidence", ""),
                    "evidence_mode": "missing_profile_item",
                    "evidence_status": "missing_profile_item",
                    "verdict": eval_row.get("verdict", ""),
                    "strict_correct": eval_row.get("strict_correct", ""),
                    "relaxed_correct": eval_row.get("relaxed_correct", ""),
                    "partial_credit": eval_row.get("partial_credit", ""),
                    "match_level": eval_row.get("match_level", ""),
                    "gt_certainty": eval_row.get("gt_certainty", ""),
                    "gt_hardness": eval_row.get("gt_hardness", ""),
                    "source_file_count_total": total_sources,
                    "source_file_chars_total": total_chars,
                    "evidence_source_count": 0,
                    "evidence_source_ratio": 0 if total_sources else "",
                    "evidence_source_chars": 0,
                    "evidence_source_char_ratio": 0 if total_chars else "",
                    "missing_evidence_source_count": 0,
                    "data_reference_count": 0,
                    "report_reference_count": 0,
                    "source_reference_count": 0,
                    "entity_reference_count": 0,
                    "relationship_reference_count": 0,
                    "claim_reference_count": 0,
                    "resolved_reference_count": 0,
                    "unresolved_reference_count": 0,
                    "resolution_method": "",
                    "resolver_available": "",
                    "model_source_files_merged": "",
                    "evidence_source_files": "",
                    "missing_evidence_source_files": "",
                    "data_references": "",
                    "profile_file": eval_row.get("profile_file", ""),
                    "evidence": "No profile item was available for this evaluated pair.",
                }
            )
    return rows, parse_errors


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def summarize(rows: list[dict[str, Any]], parse_errors: list[dict[str, str]]) -> dict[str, Any]:
    total = len(rows)
    with_sources = sum(1 for row in rows if int(row.get("evidence_source_count") or 0) > 0)
    grounded = Counter(str(row.get("evidence_mode") or "") for row in rows)
    by_attr: dict[str, dict[str, Any]] = {}
    for attr in sorted({str(row["attribute"]) for row in rows}):
        subset = [row for row in rows if row["attribute"] == attr]
        n = len(subset)
        counts = [int(row.get("evidence_source_count") or 0) for row in subset]
        ratios = [float(row.get("evidence_source_ratio") or 0) for row in subset if row.get("evidence_source_ratio") != ""]
        by_attr[attr] = {
            "rows": n,
            "evidence_coverage": with_nonzero(counts),
            "mean_evidence_source_count": sum(counts) / n if n else 0,
            "median_evidence_source_count": median(counts),
            "mean_evidence_source_ratio": sum(ratios) / len(ratios) if ratios else 0,
        }
    return {
        "rows": total,
        "profiles_with_evidence_sources": with_sources,
        "evidence_coverage": with_sources / total if total else 0,
        "evidence_mode_counts": dict(grounded),
        "attribute_summary": by_attr,
        "parse_errors": parse_errors,
    }


def with_nonzero(values: list[int]) -> float:
    return sum(1 for value in values if value > 0) / len(values) if values else 0


def median(values: list[int]) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2:
        return float(values[mid])
    return (values[mid - 1] + values[mid]) / 2


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a provenance inventory from GraphProfilerX profile files.")
    parser.add_argument("--dataset", required=True, help="Dataset label, e.g. synthpai or pandora.")
    parser.add_argument("--profiles-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=None, help="GraphRAG users root or processed_texts root.")
    parser.add_argument("--pair-level-eval", type=Path, default=None)
    parser.add_argument(
        "--pair-scope",
        default="",
        help="Optional pair-level evaluation scope to join, e.g. filtered_gt.",
    )
    parser.add_argument(
        "--only-evaluated-pairs",
        action="store_true",
        help="Keep only profile rows that appear in the selected pair-level evaluation scope.",
    )
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args()

    pair_eval = load_pair_eval(args.pair_level_eval, args.pair_scope)
    rows, parse_errors = build_rows(
        args.dataset,
        args.profiles_dir,
        args.source_root,
        pair_eval,
        only_evaluated_pairs=args.only_evaluated_pairs,
    )
    write_csv(args.out_csv, rows, FIELDS)
    summary = summarize(rows, parse_errors)
    summary.update(
        {
            "dataset": args.dataset,
            "profiles_dir": str(args.profiles_dir),
            "source_root": str(args.source_root) if args.source_root else "",
            "pair_level_eval": str(args.pair_level_eval) if args.pair_level_eval else "",
            "pair_scope": args.pair_scope,
            "only_evaluated_pairs": args.only_evaluated_pairs,
            "out_csv": str(args.out_csv),
        }
    )
    summary_path = args.summary_out or args.out_csv.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
