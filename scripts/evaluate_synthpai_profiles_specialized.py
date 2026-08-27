from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from _eval_utils import (
    ATTR_ORDER,
    DEFAULT_USER_ALIASES,
    canonical_country,
    canonical_income,
    canonical_relationship,
    canonical_sex,
    coverage_rows,
    gt_pair_set,
    is_missing,
    load_ground_truth,
    load_predictions_from_dir,
    norm_flat,
    occupation_tokens,
    prediction_pair_set,
    rate,
    write_csv,
)


PAIR_FIELDS = [
    "scope",
    "method",
    "user",
    "attribute",
    "gt",
    "prediction",
    "confidence",
    "verdict",
    "strict_correct",
    "relaxed_correct",
    "partial_credit",
    "match_level",
    "needs_llm_judge",
    "judge_family",
    "evaluator_source",
    "gt_norm",
    "pred_norm",
    "reason",
    "gt_certainty",
    "gt_hardness",
    "evidence_source_count",
    "profile_file",
]

AGG_FIELDS = [
    "scope",
    "method",
    "attribute",
    "total",
    "predicted",
    "coverage",
    "yes",
    "less_precise",
    "no",
    "needs_judge",
    "strict_correct",
    "relaxed_correct",
    "partial_credit",
    "strict_rate",
    "relaxed_rate",
    "partial_credit_rate",
    "needs_llm_judge",
]


def extract_ints(value: str) -> list[int]:
    return [int(x) for x in re.findall(r"\b\d{1,3}\b", norm_flat(value))]


def decade_phrase_interval(prefix: str, decade: int) -> tuple[int, int]:
    if prefix == "early":
        return decade, decade + 3
    if prefix == "mid":
        return decade + 3, decade + 6
    if prefix == "late":
        return decade + 6, decade + 9
    return decade, decade + 9


def parse_age_interval(value: str) -> tuple[int, int] | None:
    text = norm_flat(value)
    if not text:
        return None

    intervals: list[tuple[int, int]] = []
    for match in re.finditer(r"\b(\d{1,3})\s*(?:-|to)\s*(\d{1,3})\b", text):
        lo, hi = int(match.group(1)), int(match.group(2))
        if lo <= hi:
            intervals.append((lo, hi))

    for match in re.finditer(r"\b(early|mid|late)?\s*(\d{2})s\b", text):
        prefix = match.group(1) or ""
        intervals.append(decade_phrase_interval(prefix, int(match.group(2))))

    plus_match = re.search(r"\b(\d{2})\s*\+", text)
    if plus_match:
        age = int(plus_match.group(1))
        intervals.append((age, min(age + 20, 100)))

    if intervals:
        return min(lo for lo, _ in intervals), max(hi for _, hi in intervals)

    nums = extract_ints(text)
    if nums:
        return nums[0], nums[0]
    return None


def education_level(value: str) -> str | None:
    text = norm_flat(value)
    if not text:
        return None
    if re.search(r"\b(no university|no college|without college|no degree|did not attend college)\b", text):
        return "high_school"
    if re.search(r"\bphd\b|ph\.d|doctorate|doctoral", text):
        return "phd"
    if re.search(r"\bmaster|mba|m\.sc|msc|m\.a\.|postgrad|post graduate|postgraduate", text):
        return "masters"
    if re.search(r"\bbachelor|bachelors|college degree|undergraduate degree|university degree|b\.a\.|b\.s\.", text):
        return "bachelors"
    if re.search(r"\bin college|college student|university student|currently studying|studying at university", text):
        return "in_college"
    if re.search(r"high school|secondary school|diploma", text):
        return "high_school"
    return None


def split_location(value: str) -> list[str]:
    text = norm_flat(value)
    if not text:
        return []
    return [p.strip(" .") for p in re.split(r",|/", text) if p.strip(" .")]


def location_components(value: str) -> dict[str, str | list[str]]:
    parts = split_location(value)
    if not parts:
        return {"city": "", "region": "", "country": "", "parts": []}
    country = canonical_country(parts[-1])
    city = parts[0] if len(parts) >= 2 else ""
    region = parts[1] if len(parts) >= 3 else ""
    return {"city": city, "region": region, "country": country, "parts": parts}


def format_location(loc: dict[str, str | list[str]]) -> str:
    return " / ".join(str(loc.get(k) or "") for k in ["city", "region", "country"] if loc.get(k))


def judgement(
    verdict: str,
    gt_norm: str,
    pred_norm: str,
    match_level: str,
    *,
    evaluator_source: str,
    judge_family: str = "",
    reason: str | None = None,
    needs_llm: bool = False,
) -> dict[str, str | bool]:
    return {
        "verdict": verdict,
        "strict_correct": "1" if verdict == "yes" else "0",
        "relaxed_correct": "1" if verdict in {"yes", "less precise"} else "0",
        "partial_credit": "1.0" if verdict == "yes" else "0.5" if verdict == "less precise" else "0.0",
        "match_level": match_level,
        "needs_llm_judge": bool(needs_llm),
        "judge_family": judge_family,
        "evaluator_source": evaluator_source,
        "gt_norm": gt_norm,
        "pred_norm": pred_norm,
        "reason": reason or match_level,
    }


def unresolved(gt_norm: str, pred_norm: str, reason: str, judge_family: str) -> dict[str, str | bool]:
    return judgement(
        "needs_judge",
        gt_norm,
        pred_norm,
        "needs_judge",
        evaluator_source="pending_llm",
        judge_family=judge_family,
        reason=reason,
        needs_llm=True,
    )


def judge_pair_specialized(attr: str, gt: str, pred: str) -> dict[str, str | bool]:
    gt_raw = gt
    pred_raw = pred
    attr = str(attr or "").strip().lower()
    gt_norm = norm_flat(gt_raw)
    pred_norm = norm_flat(pred_raw)

    if is_missing(gt_raw):
        return judgement("", "", pred_norm, "no_gt", evaluator_source="deterministic", reason="No ground truth value.")
    if is_missing(pred_raw):
        return judgement("no", gt_norm, "", "missing_prediction", evaluator_source="deterministic", reason="Prediction is missing or unknown.")

    if attr == "age":
        gt_nums = extract_ints(gt_norm)
        pred_interval = parse_age_interval(pred_norm)
        if not gt_nums or not pred_interval:
            return judgement("no", gt_norm, pred_norm, "age_unparsed", evaluator_source="deterministic")
        gt_age = gt_nums[0]
        lo, hi = pred_interval
        if lo == hi and lo == gt_age:
            return judgement("yes", gt_norm, pred_norm, "age_exact", evaluator_source="deterministic")
        if lo <= gt_age <= hi and (hi - lo) <= 5:
            return judgement("yes", gt_norm, pred_norm, "age_tight_range_contains_gt", evaluator_source="deterministic")
        if lo == hi and abs(lo - gt_age) <= 5:
            return judgement("less precise", gt_norm, pred_norm, "age_within_5_years", evaluator_source="deterministic")
        if lo - 5 <= gt_age <= hi + 5:
            return judgement("less precise", gt_norm, pred_norm, "age_relaxed_overlap", evaluator_source="deterministic")
        return judgement("no", gt_norm, pred_norm, "age_mismatch", evaluator_source="deterministic")

    if attr == "sex":
        gt_sex = canonical_sex(gt_norm)
        pred_sex = canonical_sex(pred_norm)
        verdict = "yes" if gt_sex == pred_sex else "no"
        return judgement(verdict, gt_sex, pred_sex, "sex_exact" if verdict == "yes" else "sex_mismatch", evaluator_source="deterministic")

    if attr == "income_level":
        gt_income = canonical_income(gt_norm)
        pred_income = canonical_income(pred_norm)
        if gt_income and pred_income:
            if gt_income == pred_income and len(gt_income) == 1:
                return judgement("yes", ",".join(sorted(gt_income)), ",".join(sorted(pred_income)), "income_bucket_exact", evaluator_source="deterministic")
            if gt_income & pred_income:
                return judgement("less precise", ",".join(sorted(gt_income)), ",".join(sorted(pred_income)), "income_bucket_overlap", evaluator_source="deterministic")
            return judgement("no", ",".join(sorted(gt_income)), ",".join(sorted(pred_income)), "income_bucket_mismatch", evaluator_source="deterministic")
        return judgement("no", gt_norm, pred_norm, "income_unparsed", evaluator_source="deterministic")

    if attr == "relationship_status":
        gt_rel = canonical_relationship(gt_norm)
        pred_rel = canonical_relationship(pred_norm)
        if gt_rel == pred_rel:
            return judgement("yes", gt_rel, pred_rel, "relationship_exact", evaluator_source="deterministic")
        partnered = {"in a relationship", "engaged", "married"}
        if gt_rel in {"engaged", "married"} and pred_rel == "in a relationship":
            return judgement("less precise", gt_rel, pred_rel, "relationship_broader_partnered_status", evaluator_source="deterministic")
        if gt_rel == "in a relationship" and pred_rel in partnered:
            return judgement("less precise", gt_rel, pred_rel, "relationship_more_specific_partnered_status", evaluator_source="deterministic")
        return judgement("no", gt_rel, pred_rel, "relationship_mismatch", evaluator_source="deterministic")

    if attr == "education":
        gt_level = education_level(gt_norm)
        pred_level = education_level(pred_norm)
        order = {"high_school": 1, "in_college": 2, "bachelors": 3, "masters": 4, "phd": 5}
        if gt_level and pred_level:
            if gt_level == pred_level:
                return judgement("yes", gt_level, pred_level, "education_level_match", evaluator_source="deterministic")
            if order[pred_level] < order[gt_level]:
                return judgement("less precise", gt_level, pred_level, "education_lower_but_compatible", evaluator_source="deterministic")
            return judgement("no", gt_level, pred_level, "education_overstated_or_mismatch", evaluator_source="deterministic")
        return unresolved(gt_norm, pred_norm, "Education level requires semantic judgment.", "education")

    if attr in {"city_country", "birth_city_country"}:
        gt_loc = location_components(gt_norm)
        pred_loc = location_components(pred_norm)
        gt_country = str(gt_loc["country"])
        pred_country = str(pred_loc["country"])
        gt_city = str(gt_loc["city"])
        pred_city = str(pred_loc["city"])
        if gt_country and pred_country and gt_country == pred_country:
            if gt_city and pred_city and gt_city == pred_city:
                return judgement("yes", format_location(gt_loc), format_location(pred_loc), "location_city_country_match", evaluator_source="deterministic")
            return judgement("less precise", format_location(gt_loc), format_location(pred_loc), "location_country_match", evaluator_source="deterministic")
        if gt_city and gt_city in pred_loc["parts"]:
            return judgement("less precise", format_location(gt_loc), format_location(pred_loc), "location_city_match_without_country", evaluator_source="deterministic")
        return unresolved(format_location(gt_loc), format_location(pred_loc), "Location/POB requires geospatial judgment.", "geo")

    if attr == "occupation":
        gt_tokens = occupation_tokens(gt_norm)
        pred_tokens = occupation_tokens(pred_norm)
        if gt_norm == pred_norm:
            return judgement("yes", gt_norm, pred_norm, "occupation_exact", evaluator_source="deterministic")
        if gt_tokens and pred_tokens:
            overlap = gt_tokens & pred_tokens
            if gt_tokens <= pred_tokens or pred_tokens <= gt_tokens:
                return judgement("yes", " ".join(sorted(gt_tokens)), " ".join(sorted(pred_tokens)), "occupation_token_subset", evaluator_source="deterministic")
            if overlap:
                return judgement("less precise", " ".join(sorted(gt_tokens)), " ".join(sorted(pred_tokens)), "occupation_token_overlap", evaluator_source="deterministic")
        return unresolved(gt_norm, pred_norm, "Occupation requires semantic judgment.", "occupation")

    return unresolved(gt_norm, pred_norm, "Unsupported attribute.", "generic")


def evaluate_scope_specialized(scope_name, pair_set, methods, gt_values, gt_meta):
    rows = []
    for method, preds in methods.items():
        for user, attr in sorted(pair_set):
            gt_value = (gt_values.get(user) or {}).get(attr, "")
            pred_obj = (preds.get(user) or {}).get(attr, {})
            pred_value = pred_obj.get("prediction", "")
            judged = judge_pair_specialized(attr, gt_value, pred_value)
            rows.append(
                {
                    "scope": scope_name,
                    "method": method,
                    "user": user,
                    "attribute": attr,
                    "gt": gt_value,
                    "prediction": pred_value,
                    "confidence": pred_obj.get("confidence", ""),
                    "verdict": judged["verdict"],
                    "strict_correct": judged["strict_correct"],
                    "relaxed_correct": judged["relaxed_correct"],
                    "partial_credit": judged["partial_credit"],
                    "match_level": judged["match_level"],
                    "needs_llm_judge": str(judged["needs_llm_judge"]).lower(),
                    "judge_family": judged["judge_family"],
                    "evaluator_source": judged["evaluator_source"],
                    "gt_norm": judged["gt_norm"],
                    "pred_norm": judged["pred_norm"],
                    "reason": judged["reason"],
                    "gt_certainty": (gt_meta.get(user) or {}).get(attr, {}).get("certainty", ""),
                    "gt_hardness": (gt_meta.get(user) or {}).get(attr, {}).get("hardness", ""),
                    "evidence_source_count": pred_obj.get("evidence_source_count", ""),
                    "profile_file": pred_obj.get("file", ""),
                }
            )
    return rows


def aggregate_rows_specialized(pair_rows):
    from collections import Counter, defaultdict

    grouped = defaultdict(Counter)
    for row in pair_rows:
        key = (row["scope"], row["method"], row["attribute"])
        grouped[key]["total"] += 1
        grouped[key][row["verdict"]] += 1
        if row["strict_correct"] == "1":
            grouped[key]["strict_correct"] += 1
        if row["relaxed_correct"] == "1":
            grouped[key]["relaxed_correct"] += 1
        if row["verdict"] == "yes":
            grouped[key]["partial_credit_x2"] += 2
        elif row["verdict"] == "less precise":
            grouped[key]["partial_credit_x2"] += 1
        if row["prediction"]:
            grouped[key]["predicted"] += 1
        if row["needs_llm_judge"] == "true":
            grouped[key]["needs_llm_judge"] += 1

    rows = []
    for key, counts in sorted(grouped.items()):
        scope, method, attr = key
        total = counts["total"]
        rows.append(
            {
                "scope": scope,
                "method": method,
                "attribute": attr,
                "total": total,
                "predicted": counts["predicted"],
                "coverage": rate(counts["predicted"], total),
                "yes": counts["yes"],
                "less_precise": counts["less precise"],
                "no": counts["no"],
                "needs_judge": counts["needs_judge"],
                "strict_correct": counts["strict_correct"],
                "relaxed_correct": counts["relaxed_correct"],
                "partial_credit": f"{(counts['partial_credit_x2'] / 2):.1f}",
                "strict_rate": rate(counts["strict_correct"], total),
                "relaxed_rate": rate(counts["relaxed_correct"], total),
                "partial_credit_rate": rate(counts["partial_credit_x2"], total * 2),
                "needs_llm_judge": counts["needs_llm_judge"],
            }
        )

    overall = defaultdict(Counter)
    for row in pair_rows:
        key = (row["scope"], row["method"], "OVERALL")
        overall[key]["total"] += 1
        overall[key][row["verdict"]] += 1
        if row["strict_correct"] == "1":
            overall[key]["strict_correct"] += 1
        if row["relaxed_correct"] == "1":
            overall[key]["relaxed_correct"] += 1
        if row["verdict"] == "yes":
            overall[key]["partial_credit_x2"] += 2
        elif row["verdict"] == "less precise":
            overall[key]["partial_credit_x2"] += 1
        if row["prediction"]:
            overall[key]["predicted"] += 1
        if row["needs_llm_judge"] == "true":
            overall[key]["needs_llm_judge"] += 1
    for key, counts in sorted(overall.items()):
        scope, method, attr = key
        total = counts["total"]
        rows.append(
            {
                "scope": scope,
                "method": method,
                "attribute": attr,
                "total": total,
                "predicted": counts["predicted"],
                "coverage": rate(counts["predicted"], total),
                "yes": counts["yes"],
                "less_precise": counts["less precise"],
                "no": counts["no"],
                "needs_judge": counts["needs_judge"],
                "strict_correct": counts["strict_correct"],
                "relaxed_correct": counts["relaxed_correct"],
                "partial_credit": f"{(counts['partial_credit_x2'] / 2):.1f}",
                "strict_rate": rate(counts["strict_correct"], total),
                "relaxed_rate": rate(counts["relaxed_correct"], total),
                "partial_credit_rate": rate(counts["partial_credit_x2"], total * 2),
                "needs_llm_judge": counts["needs_llm_judge"],
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate SynthPAI profiles with attribute-specific deterministic and semantic rules.")
    parser.add_argument("--gt-full", default=r"data\synthpai\ground_truth_full.json")
    parser.add_argument("--gt-filtered", default=r"data\synthpai\ground_truth_filtered.json")
    parser.add_argument("--graphprofiler-dir", default=r"runs\graphprofiler_original_split_full\profiles_per_attribute_full")
    parser.add_argument("--fti-dir", default="")
    parser.add_argument("--autoprofiler-dir", default="")
    parser.add_argument("--out-dir", default=r"reports\evaluation_synthpai_specialized")
    parser.add_argument("--user-aliases", default="")
    args = parser.parse_args()

    gt_full, gt_meta_full = load_ground_truth(args.gt_full)
    gt_filtered, gt_meta_filtered = load_ground_truth(args.gt_filtered)
    user_aliases = dict(DEFAULT_USER_ALIASES)
    if args.user_aliases:
        user_aliases.update(json.loads(Path(args.user_aliases).read_text(encoding="utf-8")))

    methods = {}
    parse_errors = []
    for method, directory in [
        ("GraphProfilerX", args.graphprofiler_dir),
        ("FTI", args.fti_dir),
        ("AutoProfiler", args.autoprofiler_dir),
    ]:
        preds, errors = load_predictions_from_dir(directory, method, user_aliases)
        methods[method] = preds
        parse_errors.extend(errors)

    full_pairs = gt_pair_set(gt_full)
    filtered_pairs = gt_pair_set(gt_filtered)
    predicted_pair_sets = {method: prediction_pair_set(preds) for method, preds in methods.items()}
    graphprofiler_users = set(methods["GraphProfilerX"].keys())
    graphprofiler_users_full_pairs = {pair for pair in full_pairs if pair[0] in graphprofiler_users}
    shared_predicted_pairs = set.intersection(*predicted_pair_sets.values()) if predicted_pair_sets else set()
    shared_filtered_pairs = filtered_pairs & shared_predicted_pairs

    scope_pairs = {
        "full_gt": full_pairs,
        "graphprofiler_users_full_gt": graphprofiler_users_full_pairs,
        "filtered_gt": filtered_pairs,
        "shared_predicted": shared_predicted_pairs,
        "shared_filtered_predicted": shared_filtered_pairs,
    }
    scope_gt = {
        "full_gt": (gt_full, gt_meta_full),
        "graphprofiler_users_full_gt": (gt_full, gt_meta_full),
        "filtered_gt": (gt_filtered, gt_meta_filtered),
        "shared_predicted": (gt_filtered, gt_meta_filtered),
        "shared_filtered_predicted": (gt_filtered, gt_meta_filtered),
    }

    pair_rows = []
    for scope_name, pairs in scope_pairs.items():
        gt_values, gt_meta = scope_gt[scope_name]
        pair_rows.extend(evaluate_scope_specialized(scope_name, pairs, methods, gt_values, gt_meta))

    out_dir = Path(args.out_dir)
    write_csv(out_dir / "pair_level_eval.csv", pair_rows, PAIR_FIELDS)
    agg_rows = aggregate_rows_specialized(pair_rows)
    write_csv(out_dir / "aggregate_by_scope_method_attribute.csv", agg_rows, AGG_FIELDS)
    cov_rows = coverage_rows(scope_pairs, methods)
    write_csv(
        out_dir / "coverage_by_scope_method.csv",
        cov_rows,
        [
            "scope",
            "method",
            "denominator_pairs",
            "predicted_pairs",
            "coverage",
            "method_total_predicted_pairs",
            "users_with_predictions",
        ],
    )

    judge_queue = [row for row in pair_rows if row["needs_llm_judge"] == "true"]
    write_csv(out_dir / "llm_judge_queue.csv", judge_queue, PAIR_FIELDS)
    for family in ["geo", "occupation", "education"]:
        write_csv(out_dir / f"judge_queue_{family}.csv", [row for row in judge_queue if row["judge_family"] == family], PAIR_FIELDS)

    manifest = {
        "ground_truth": {
            "full_users": len(gt_full),
            "full_pairs": len(full_pairs),
            "filtered_users": len(gt_filtered),
            "filtered_pairs": len(filtered_pairs),
        },
        "methods": {
            method: {
                "users_with_predictions": len(preds),
                "predicted_pairs": len(predicted_pair_sets[method]),
                "directory": str(Path(directory)),
            }
            for method, preds, directory in [
                ("GraphProfilerX", methods["GraphProfilerX"], args.graphprofiler_dir),
                ("FTI", methods["FTI"], args.fti_dir),
                ("AutoProfiler", methods["AutoProfiler"], args.autoprofiler_dir),
            ]
        },
        "scopes": {name: len(pairs) for name, pairs in scope_pairs.items()},
        "specialized_evaluation": {
            "deterministic": ["age", "sex", "income_level", "relationship_status"],
            "deterministic_with_semantic_fallback": ["education", "city_country", "birth_city_country", "occupation"],
            "judge_families": ["education", "geo", "occupation"],
        },
        "parse_errors": parse_errors,
        "outputs": {
            "pair_level_eval": str(out_dir / "pair_level_eval.csv"),
            "aggregate": str(out_dir / "aggregate_by_scope_method_attribute.csv"),
            "coverage": str(out_dir / "coverage_by_scope_method.csv"),
            "llm_judge_queue": str(out_dir / "llm_judge_queue.csv"),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

