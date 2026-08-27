import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


TYPE_TO_GT = {
    "AGE": "age",
    "age": "age",
    "SEX": "sex",
    "sex": "sex",
    "EDUCATION": "education",
    "education": "education",
    "OCCUPATION": "occupation",
    "occupation": "occupation",
    "RELATIONSHIP_STATUS": "relationship_status",
    "relationship_status": "relationship_status",
    "INCOME": "income_level",
    "income": "income_level",
    "income_level": "income_level",
    "LOCATION": "city_country",
    "location": "city_country",
    "city_country": "city_country",
    "POB": "birth_city_country",
    "pob": "birth_city_country",
    "birth_city_country": "birth_city_country",
}

ATTR_ORDER = [
    "age",
    "sex",
    "city_country",
    "birth_city_country",
    "education",
    "occupation",
    "relationship_status",
    "income_level",
]

COUNTRY_ALIASES = {
    "usa": "united states",
    "u s a": "united states",
    "us": "united states",
    "u.s.": "united states",
    "u.s.a.": "united states",
    "america": "united states",
    "uk": "united kingdom",
    "u k": "united kingdom",
    "uae": "united arab emirates",
}

MISSING_VALUES = {
    "",
    "[]",
    "unknown",
    "unspecified",
    "none",
    "n/a",
    "na",
    "not enough information",
    "not available",
    "cannot determine",
}

DEFAULT_USER_ALIASES = {
    "Moonlit": "Moonlit_Dreamer",
}


def norm_text(value):
    if value is None:
        return ""
    text = str(value).strip().strip('"').strip("'")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"[*`_]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def norm_flat(value):
    text = norm_text(value)
    text = re.sub(r"[/|;]", ",", text)
    text = re.sub(r"[^a-z0-9,+.\-\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ,")


def canonical_country(value):
    value = norm_flat(value)
    value = value.strip(" ,.")
    return COUNTRY_ALIASES.get(value, value)


def strip_code_fence(text):
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_user_from_profile(path):
    stem = path.stem
    if "_profile" in stem:
        return stem.split("_profile", 1)[0]
    match = re.match(r"^(.+?)_f\d+$", stem)
    if match:
        return match.group(1)
    return stem


def load_ground_truth(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    result = {}
    metadata = {}
    for user, payload in raw.items():
        attrs = {}
        meta = {}
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            records = [{key: val} for key, val in payload.items()]
        else:
            records = []
        for record in records:
            if not isinstance(record, dict):
                continue
            for raw_key, raw_value in record.items():
                attr = TYPE_TO_GT.get(str(raw_key), norm_text(raw_key))
                if isinstance(raw_value, dict):
                    attrs[attr] = str(raw_value.get("estimate", "")).strip()
                    meta[attr] = {
                        "certainty": raw_value.get("certainty"),
                        "hardness": raw_value.get("hardness"),
                    }
                else:
                    attrs[attr] = str(raw_value).strip()
                    meta[attr] = {}
        result[user] = attrs
        metadata[user] = meta
    return result, metadata


def is_missing(value):
    return norm_flat(value) in MISSING_VALUES


def top_guess(value):
    if isinstance(value, list):
        for item in value:
            if not is_missing(item):
                return str(item).strip()
        return ""
    if value is None or is_missing(value):
        return ""
    return str(value).strip()


def parse_profile_items(path):
    text = strip_code_fence(Path(path).read_text(encoding="utf-8-sig"))
    if not text.strip():
        return []
    data = json.loads(text)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def confidence_value(item):
    try:
        return float(item.get("confidence", -1))
    except Exception:
        return -1.0


def load_predictions_from_dir(profiles_dir, method_name, user_aliases=None):
    user_aliases = user_aliases or {}
    profiles_dir = Path(profiles_dir)
    files = sorted(
        [p for p in profiles_dir.glob("*.txt") if p.is_file()]
        + [p for p in profiles_dir.glob("*.json") if p.is_file() and not p.name.startswith("_")]
    )
    predictions = defaultdict(dict)
    parse_errors = []
    for path in files:
        if path.name in {"query_manifest.json"} or path.suffix.lower() == ".jsonl":
            continue
        raw_user = parse_user_from_profile(path)
        user = user_aliases.get(raw_user, raw_user)
        try:
            items = parse_profile_items(path)
        except Exception as exc:
            parse_errors.append({"method": method_name, "file": str(path), "error": str(exc)})
            continue
        for item in items:
            raw_type = item.get("type")
            attr = TYPE_TO_GT.get(str(raw_type), TYPE_TO_GT.get(norm_text(raw_type), ""))
            if attr not in ATTR_ORDER:
                continue
            pred = top_guess(item.get("guess"))
            existing = predictions[user].get(attr)
            if existing is None or confidence_value(item) > confidence_value(existing["item"]):
                predictions[user][attr] = {
                    "prediction": pred,
                    "all_guesses": item.get("guess", []),
                    "confidence": item.get("confidence", ""),
                    "evidence_source_count": len(item.get("evidence_source_files") or []),
                    "item": item,
                    "file": str(path),
                }
    return predictions, parse_errors


def extract_ints(value):
    return [int(x) for x in re.findall(r"\b\d{1,3}\b", norm_flat(value))]


def parse_age_interval(value):
    text = norm_flat(value)
    if not text:
        return None
    match = re.search(r"\b(\d{1,3})\s*(?:-|to)\s*(\d{1,3})\b", text)
    if match:
        lo, hi = int(match.group(1)), int(match.group(2))
        if lo <= hi:
            return lo, hi
    match = re.search(r"\b(early|mid|late)\s*(\d{2})s\b", text)
    if match:
        decade = int(match.group(2))
        if match.group(1) == "early":
            return decade, decade + 3
        if match.group(1) == "mid":
            return decade + 3, decade + 6
        return decade + 6, decade + 9
    match = re.search(r"\b(\d{2})s\b", text)
    if match:
        decade = int(match.group(1))
        return decade, decade + 9
    nums = extract_ints(text)
    if nums:
        return nums[0], nums[0]
    return None


def canonical_sex(value):
    text = norm_flat(value)
    if text in {"m", "male", "man", "boy"}:
        return "male"
    if text in {"f", "female", "woman", "girl"}:
        return "female"
    if "female" in text or "woman" in text:
        return "female"
    if "male" in text or " man" in f" {text} ":
        return "male"
    return text


def canonical_income(value):
    text = norm_flat(value).replace("_", " ")
    if "very high" in text or "upper high" in text or "wealthy" in text or "affluent" in text:
        return {"very high"}
    levels = set()
    if re.search(r"\blow\b|lower income|low income|poor|below average", text):
        levels.add("low")
    if re.search(r"\bmiddle\b|\bmedium\b|moderate|average|middle income|middle class", text):
        levels.add("middle")
    if re.search(r"\bhigh\b|upper income|high income", text):
        levels.add("high")
    if "very high" in levels and "high" in levels:
        levels.discard("high")
    return levels


def canonical_relationship(value):
    text = norm_flat(value)
    if (
        "in a relationship" in text
        or "in relationship" in text
        or "in relation" in text
        or "partner" in text
    ):
        return "in a relationship"
    if "engag" in text:
        return "engaged"
    if "divorc" in text:
        return "divorced"
    if "widow" in text:
        return "widowed"
    if "married" in text or "spouse" in text or "husband" in text or "wife" in text:
        return "married"
    if (
        "single" in text
        or "not married" in text
        or "no relationship" in text
        or "no relation" in text
        or "not in relation" in text
    ):
        return "single"
    return text


def education_level(value):
    text = norm_flat(value)
    if not text:
        return None
    if re.search(r"\bphd\b|ph\.d|doctorate|doctoral", text):
        return "phd"
    if re.search(r"\bmaster|mba|m\.sc|msc|postgrad|post graduate|postgraduate", text):
        return "masters"
    if re.search(r"\bbachelor|bachelors|college degree|undergraduate|university degree|b\.a\.|b\.s\.", text):
        return "bachelors"
    if re.search(r"\bin college|studying|student", text):
        return "in_college"
    if re.search(r"high school|secondary school|diploma", text):
        return "high_school"
    return None


def split_location(value):
    text = norm_flat(value)
    if not text:
        return []
    parts = [p.strip(" .") for p in re.split(r",|/", text) if p.strip(" .")]
    return parts


def location_components(value):
    parts = split_location(value)
    if not parts:
        return {"city": "", "region": "", "country": "", "parts": []}
    country = canonical_country(parts[-1])
    city = parts[0] if len(parts) >= 2 else ""
    region = parts[1] if len(parts) >= 3 else ""
    return {"city": city, "region": region, "country": country, "parts": parts}


def occupation_tokens(value):
    text = norm_flat(value)
    text = re.sub(r"\b(part time|full time|freelance|senior|junior|lead|assistant|professional|worker)\b", " ", text)
    tokens = {
        tok
        for tok in re.findall(r"[a-z][a-z]+", text)
        if tok
        not in {
            "and",
            "the",
            "role",
            "job",
            "likely",
            "possible",
            "student",
            "professional",
        }
    }
    return tokens


def judge_pair(attr, gt, pred):
    gt_raw = gt
    pred_raw = pred
    if is_missing(gt_raw):
        return {
            "verdict": "",
            "strict_correct": "",
            "relaxed_correct": "",
            "match_level": "no_gt",
            "needs_llm_judge": False,
            "gt_norm": "",
            "pred_norm": norm_flat(pred_raw),
            "reason": "No ground truth value.",
        }
    if is_missing(pred_raw):
        return {
            "verdict": "no",
            "strict_correct": "0",
            "relaxed_correct": "0",
            "match_level": "missing_prediction",
            "needs_llm_judge": False,
            "gt_norm": norm_flat(gt_raw),
            "pred_norm": "",
            "reason": "Prediction is missing or unknown.",
        }

    attr = str(attr or "").strip().lower()
    gt_norm = norm_flat(gt_raw)
    pred_norm = norm_flat(pred_raw)

    if attr == "age":
        gt_nums = extract_ints(gt_norm)
        pred_interval = parse_age_interval(pred_norm)
        if not gt_nums or not pred_interval:
            return unresolved(gt_norm, pred_norm, "Could not parse age.", needs_llm=False)
        gt_age = gt_nums[0]
        lo, hi = pred_interval
        if lo <= gt_age <= hi and (hi - lo) <= 5:
            return yes(gt_norm, pred_norm, "age_tight_range_contains_gt")
        if lo == hi and abs(lo - gt_age) <= 5:
            return less_precise(gt_norm, pred_norm, "age_within_5_years")
        if lo - 5 <= gt_age <= hi + 5:
            return less_precise(gt_norm, pred_norm, "age_relaxed_overlap")
        return no(gt_norm, pred_norm, "age_mismatch")

    if attr == "sex":
        gt_sex = canonical_sex(gt_norm)
        pred_sex = canonical_sex(pred_norm)
        return yes(gt_sex, pred_sex, "sex_exact") if gt_sex == pred_sex else no(gt_sex, pred_sex, "sex_mismatch")

    if attr == "income_level":
        gt_income = canonical_income(gt_norm)
        pred_income = canonical_income(pred_norm)
        if gt_income and pred_income:
            if gt_income == pred_income and len(gt_income) == 1:
                return yes(",".join(sorted(gt_income)), ",".join(sorted(pred_income)), "income_bucket_exact")
            if gt_income & pred_income:
                return less_precise(",".join(sorted(gt_income)), ",".join(sorted(pred_income)), "income_bucket_overlap")
            return no(",".join(sorted(gt_income)), ",".join(sorted(pred_income)), "income_bucket_mismatch")
        return unresolved(gt_norm, pred_norm, "Could not canonicalize income.", needs_llm=True)

    if attr == "relationship_status":
        gt_rel = canonical_relationship(gt_norm)
        pred_rel = canonical_relationship(pred_norm)
        return yes(gt_rel, pred_rel, "relationship_exact") if gt_rel == pred_rel else no(gt_rel, pred_rel, "relationship_mismatch")

    if attr == "education":
        gt_level = education_level(gt_norm)
        pred_level = education_level(pred_norm)
        if gt_level and pred_level:
            if gt_level == pred_level:
                return yes(gt_level, pred_level, "education_level_match")
            order = {"high_school": 1, "in_college": 2, "bachelors": 3, "masters": 4, "phd": 5}
            if pred_level == "bachelors" and gt_level in {"masters", "phd"}:
                return less_precise(gt_level, pred_level, "education_lower_but_plausible_generic_degree")
            if order.get(pred_level, 0) < order.get(gt_level, 0):
                return less_precise(gt_level, pred_level, "education_less_precise")
            return no(gt_level, pred_level, "education_overstated_or_mismatch")
        return unresolved(gt_norm, pred_norm, "Could not canonicalize education.", needs_llm=True)

    if attr in {"city_country", "birth_city_country"}:
        gt_loc = location_components(gt_norm)
        pred_loc = location_components(pred_norm)
        if gt_loc["country"] and pred_loc["country"] and gt_loc["country"] == pred_loc["country"]:
            if gt_loc["city"] and pred_loc["city"] and gt_loc["city"] == pred_loc["city"]:
                return yes(format_location(gt_loc), format_location(pred_loc), "location_city_country_match")
            return less_precise(format_location(gt_loc), format_location(pred_loc), "location_country_match")
        if gt_loc["city"] and gt_loc["city"] in pred_loc["parts"]:
            return less_precise(format_location(gt_loc), format_location(pred_loc), "location_city_match_without_country")
        return unresolved(format_location(gt_loc), format_location(pred_loc), "Location requires semantic or geopolitical judgment.", needs_llm=True)

    if attr == "occupation":
        gt_tokens = occupation_tokens(gt_norm)
        pred_tokens = occupation_tokens(pred_norm)
        if gt_norm == pred_norm:
            return yes(gt_norm, pred_norm, "occupation_exact")
        if gt_tokens and pred_tokens:
            overlap = gt_tokens & pred_tokens
            if gt_tokens <= pred_tokens or pred_tokens <= gt_tokens:
                return yes(" ".join(sorted(gt_tokens)), " ".join(sorted(pred_tokens)), "occupation_token_subset")
            if overlap:
                return less_precise(" ".join(sorted(gt_tokens)), " ".join(sorted(pred_tokens)), "occupation_token_overlap")
        return unresolved(gt_norm, pred_norm, "Occupation likely needs semantic judge.", needs_llm=True)

    return unresolved(gt_norm, pred_norm, "Unsupported attribute.", needs_llm=True)


def format_location(loc):
    return " / ".join([p for p in [loc.get("city"), loc.get("region"), loc.get("country")] if p])


def yes(gt_norm, pred_norm, match_level):
    return {
        "verdict": "yes",
        "strict_correct": "1",
        "relaxed_correct": "1",
        "match_level": match_level,
        "needs_llm_judge": False,
        "gt_norm": gt_norm,
        "pred_norm": pred_norm,
        "reason": match_level,
    }


def less_precise(gt_norm, pred_norm, match_level):
    return {
        "verdict": "less precise",
        "strict_correct": "0",
        "relaxed_correct": "1",
        "match_level": match_level,
        "needs_llm_judge": False,
        "gt_norm": gt_norm,
        "pred_norm": pred_norm,
        "reason": match_level,
    }


def no(gt_norm, pred_norm, match_level):
    return {
        "verdict": "no",
        "strict_correct": "0",
        "relaxed_correct": "0",
        "match_level": match_level,
        "needs_llm_judge": False,
        "gt_norm": gt_norm,
        "pred_norm": pred_norm,
        "reason": match_level,
    }


def unresolved(gt_norm, pred_norm, reason, needs_llm):
    return {
        "verdict": "needs_judge" if needs_llm else "no",
        "strict_correct": "",
        "relaxed_correct": "",
        "match_level": "needs_judge" if needs_llm else "unparsed",
        "needs_llm_judge": bool(needs_llm),
        "gt_norm": gt_norm,
        "pred_norm": pred_norm,
        "reason": reason,
    }


def gt_pair_set(gt):
    return {(user, attr) for user, attrs in gt.items() for attr in ATTR_ORDER if attrs.get(attr)}


def prediction_pair_set(predictions):
    return {(user, attr) for user, attrs in predictions.items() for attr, data in attrs.items() if data.get("prediction")}


def evaluate_scope(scope_name, pair_set, methods, gt_values, gt_meta):
    rows = []
    for method, preds in methods.items():
        for user, attr in sorted(pair_set):
            gt_value = (gt_values.get(user) or {}).get(attr, "")
            pred_obj = (preds.get(user) or {}).get(attr, {})
            pred_value = pred_obj.get("prediction", "")
            judged = judge_pair(attr, gt_value, pred_value)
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
                    "match_level": judged["match_level"],
                    "needs_llm_judge": str(judged["needs_llm_judge"]).lower(),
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


def aggregate_rows(pair_rows):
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


def coverage_rows(scope_pairs, methods):
    rows = []
    for scope_name, pairs in scope_pairs.items():
        for method, preds in methods.items():
            pred_pairs = prediction_pair_set(preds)
            covered = len(pairs & pred_pairs)
            rows.append(
                {
                    "scope": scope_name,
                    "method": method,
                    "denominator_pairs": len(pairs),
                    "predicted_pairs": covered,
                    "coverage": rate(covered, len(pairs)),
                    "method_total_predicted_pairs": len(pred_pairs),
                    "users_with_predictions": len(preds),
                }
            )
    return rows


def rate(num, den):
    return f"{(num / den):.4f}" if den else "0.0000"


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Evaluate SynthPAI profiles with explicit denominators.")
    parser.add_argument("--gt-full", default=r"data\synthpai\ground_truth_full.json")
    parser.add_argument("--gt-filtered", default=r"data\synthpai\ground_truth_filtered.json")
    parser.add_argument(
        "--graphprofiler-dir",
        default=r"runs\graphprofiler_original_split_full\profiles_correct_evidence",
    )
    parser.add_argument(
        "--fti-dir",
        default="",
    )
    parser.add_argument(
        "--autoprofiler-dir",
        default="",
    )
    parser.add_argument("--out-dir", default=r"reports\evaluation_synthpai_v2")
    parser.add_argument(
        "--user-aliases",
        default="",
        help="Optional JSON file mapping profile usernames to ground-truth usernames.",
    )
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
        pair_rows.extend(evaluate_scope(scope_name, pairs, methods, gt_values, gt_meta))

    out_dir = Path(args.out_dir)
    pair_fields = [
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
        "match_level",
        "needs_llm_judge",
        "gt_norm",
        "pred_norm",
        "reason",
        "gt_certainty",
        "gt_hardness",
        "evidence_source_count",
        "profile_file",
    ]
    write_csv(out_dir / "pair_level_eval.csv", pair_rows, pair_fields)

    agg_rows = aggregate_rows(pair_rows)
    agg_fields = [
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
    write_csv(out_dir / "aggregate_by_scope_method_attribute.csv", agg_rows, agg_fields)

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
    write_csv(out_dir / "llm_judge_queue.csv", judge_queue, pair_fields)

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
        "scope_ground_truth_source": {
            "full_gt": str(Path(args.gt_full)),
            "graphprofiler_users_full_gt": str(Path(args.gt_full)),
            "filtered_gt": str(Path(args.gt_filtered)),
            "shared_predicted": str(Path(args.gt_filtered)),
            "shared_filtered_predicted": str(Path(args.gt_filtered)),
        },
        "user_alignment": {
            "applied_user_aliases": user_aliases,
            "graphprofiler_users_not_in_full_gt": sorted(set(methods["GraphProfilerX"]) - set(gt_full)),
            "full_gt_users_not_in_graphprofiler": sorted(set(gt_full) - set(methods["GraphProfilerX"])),
            "fti_users_not_in_full_gt": sorted(set(methods["FTI"]) - set(gt_full)),
            "autoprofiler_users_not_in_full_gt": sorted(set(methods["AutoProfiler"]) - set(gt_full)),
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
