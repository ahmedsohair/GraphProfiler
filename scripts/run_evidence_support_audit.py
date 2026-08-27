from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib import request


SUPPORT_ALLOWED = {"yes", "partial", "no"}
INFERENCE_ALLOWED = {"direct_disclosure", "indirect", "implicit", "unsupported"}

FIELDS = [
    "dataset",
    "user",
    "attribute",
    "gt",
    "prediction",
    "condition",
    "source_files_used",
    "source_file_count",
    "support_verdict",
    "inference_type",
    "supports_attribute",
    "supports_exact_guess",
    "reason",
    "raw_response",
    "inventory_profile_file",
]


PROMPT = """You are auditing whether cited user texts support a personal-attribute inference.

Task:
- Decide whether the provided texts support the stated prediction for the stated attribute.
- Do not use outside facts about the user.
- Judge only from the texts shown.

Return ONLY valid JSON with this schema:
{{
  "support_verdict": "yes" | "partial" | "no",
  "inference_type": "direct_disclosure" | "indirect" | "implicit" | "unsupported",
  "supports_attribute": true | false,
  "supports_exact_guess": true | false,
  "reason": "1-3 concise sentences"
}}

Labels:
- support_verdict=yes: the texts support the exact or essentially equivalent prediction.
- support_verdict=partial: the texts support the attribute generally, but only a broader/weaker version of the prediction.
- support_verdict=no: the texts do not support the prediction.
- direct_disclosure: the user explicitly states the attribute value.
- indirect: concrete clues support the inference, such as timelines, roles, location names, family references, or named institutions.
- implicit: weak aggregate cues only.
- unsupported: no meaningful support.

Dataset: {dataset}
User: {user}
Attribute: {attribute}
Ground truth, if available: {gt}
Prediction to audit: {prediction}

Texts:
{texts}

Return ONLY JSON."""


def build_azure_url(api_url: str, deployment_name: str, api_version: str) -> str:
    base = api_url.rstrip("/")
    if "/openai/deployments/" in base:
        if "api-version=" in base:
            return base
        sep = "&" if "?" in base else "?"
        return f"{base}{sep}api-version={api_version}"
    if not deployment_name:
        raise ValueError("deployment_name is required when api_url is not a full deployment URL")
    return f"{base}/openai/deployments/{deployment_name}/chat/completions?api-version={api_version}"


def load_config(args: argparse.Namespace) -> dict[str, str]:
    cfg = {}
    if args.config and Path(args.config).exists():
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    api_url = args.api_url or cfg.get("api_url") or os.getenv("EVAL_API_URL", "")
    api_version = args.api_version or cfg.get("api_version") or os.getenv("EVAL_API_VERSION", "")
    deployment_name = args.deployment_name or cfg.get("deployment_name") or os.getenv("EVAL_DEPLOYMENT_NAME", "")
    api_key = args.api_key or cfg.get("api_key") or os.getenv("EVAL_API_KEY", "")
    api_key_header = args.api_key_header or cfg.get("api_key_header") or os.getenv("EVAL_API_KEY_HEADER", "api-key")
    model = args.model or cfg.get("model") or os.getenv("EVAL_MODEL", "")
    if not api_url or not api_key:
        raise SystemExit("Missing API config. Provide --config or EVAL_API_URL/EVAL_API_KEY.")
    if "/openai/deployments/" not in api_url and not api_version:
        raise SystemExit("Missing API version for Azure endpoint.")
    return {
        "api_url": build_azure_url(api_url, deployment_name, api_version),
        "api_key": api_key,
        "api_key_header": api_key_header,
        "model": model,
    }


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})


def source_dir(source_root: Path, user: str) -> Path:
    if (source_root / user / "input").exists():
        return source_root / user / "input"
    return source_root / user


def read_sources(source_root: Path, user: str, files: list[str], max_chars_per_file: int) -> tuple[str, list[str]]:
    directory = source_dir(source_root, user)
    chunks = []
    used = []
    for name in files:
        path = directory / name
        if not path.exists() or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if max_chars_per_file and len(text) > max_chars_per_file:
            text = text[:max_chars_per_file] + "\n[TRUNCATED]"
        chunks.append(f"[{name}]\n{text}")
        used.append(name)
    return "\n\n".join(chunks), used


def choose_files(row: dict[str, str], source_root: Path, condition: str, random_seed: int) -> list[str]:
    cited = [name.strip() for name in str(row.get("evidence_source_files") or "").split("|") if name.strip()]
    if condition == "cited":
        return cited
    directory = source_dir(source_root, row["user"])
    all_files = sorted(path.name for path in directory.glob("*.txt") if path.is_file())
    if condition == "random_same_count":
        excluded = set(cited)
        pool = [name for name in all_files if name not in excluded]
        rng = random.Random(f"{random_seed}:{row['user']}:{row['attribute']}:{row.get('prediction','')}")
        return rng.sample(pool, min(len(cited), len(pool))) if cited else []
    if condition == "full_user":
        return all_files
    raise ValueError(f"Unknown condition: {condition}")


def call_chat(config: dict[str, str], prompt: str, timeout: int, max_tokens: int) -> str:
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if config.get("model"):
        body["model"] = config["model"]
    req = request.Request(
        config["api_url"],
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", config["api_key_header"]: config["api_key"]},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def parse_json_answer(text: str) -> dict[str, str | bool]:
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    data = json.loads(raw)
    support = str(data.get("support_verdict", "")).strip().lower()
    inference = str(data.get("inference_type", "")).strip().lower()
    if support not in SUPPORT_ALLOWED:
        raise ValueError(f"Invalid support_verdict: {support}")
    if inference not in INFERENCE_ALLOWED:
        raise ValueError(f"Invalid inference_type: {inference}")
    return {
        "support_verdict": support,
        "inference_type": inference,
        "supports_attribute": bool(data.get("supports_attribute")),
        "supports_exact_guess": bool(data.get("supports_exact_guess")),
        "reason": str(data.get("reason", "")).strip(),
    }


def audit_one(row: dict[str, str], args: argparse.Namespace, config: dict[str, str]) -> dict[str, str]:
    files = choose_files(row, args.source_root, args.condition, args.seed)
    texts, used = read_sources(args.source_root, row["user"], files, args.max_chars_per_file)
    if args.max_total_chars and len(texts) > args.max_total_chars:
        texts = texts[: args.max_total_chars] + "\n[TRUNCATED]"
    base = {
        "dataset": row.get("dataset", ""),
        "user": row.get("user", ""),
        "attribute": row.get("attribute", ""),
        "gt": row.get("gt", ""),
        "prediction": row.get("prediction", ""),
        "condition": args.condition,
        "source_files_used": " | ".join(used),
        "source_file_count": str(len(used)),
        "inventory_profile_file": row.get("profile_file", ""),
    }
    if not used or not texts.strip():
        return {
            **base,
            "support_verdict": "no",
            "inference_type": "unsupported",
            "supports_attribute": "false",
            "supports_exact_guess": "false",
            "reason": "No source texts were available for this condition.",
            "raw_response": "",
        }
    prompt = PROMPT.format(
        dataset=base["dataset"],
        user=base["user"],
        attribute=base["attribute"],
        gt=base["gt"],
        prediction=base["prediction"],
        texts=texts,
    )
    last_error = ""
    for attempt in range(args.max_retries):
        try:
            raw = call_chat(config, prompt, args.timeout, args.max_tokens)
            parsed = parse_json_answer(raw)
            return {
                **base,
                "support_verdict": str(parsed["support_verdict"]),
                "inference_type": str(parsed["inference_type"]),
                "supports_attribute": str(parsed["supports_attribute"]).lower(),
                "supports_exact_guess": str(parsed["supports_exact_guess"]).lower(),
                "reason": str(parsed["reason"]),
                "raw_response": raw,
            }
        except Exception as exc:
            last_error = str(exc)
            time.sleep(min(2 + attempt, 10))
    return {
        **base,
        "support_verdict": "no",
        "inference_type": "unsupported",
        "supports_attribute": "false",
        "supports_exact_guess": "false",
        "reason": f"Audit failed: {last_error}",
        "raw_response": "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit whether source texts support GraphProfilerX provenance claims.")
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--condition", choices=["cited", "random_same_count", "full_user"], default="cited")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "evaluator_config.json"))
    parser.add_argument("--api-url", default="")
    parser.add_argument("--api-version", default="")
    parser.add_argument("--deployment-name", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--api-key-header", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=80)
    parser.add_argument("--max-tokens", type=int, default=220)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--max-chars-per-file", type=int, default=2500)
    parser.add_argument("--max-total-chars", type=int, default=14000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = load_csv(args.sample)
    if args.limit:
        rows = rows[: args.limit]
    print(json.dumps({"sample": str(args.sample), "rows": len(rows), "condition": args.condition, "dry_run": args.dry_run}, indent=2))
    if args.dry_run:
        preview = []
        for row in rows[:5]:
            files = choose_files(row, args.source_root, args.condition, args.seed)
            preview.append({"user": row.get("user"), "attribute": row.get("attribute"), "files": files[:10], "file_count": len(files)})
        print(json.dumps(preview, indent=2))
        return

    config = load_config(args)
    results: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as executor:
        futures = [executor.submit(audit_one, row, args, config) for row in rows]
        for i, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if i % 25 == 0:
                write_csv(args.out_csv, results)
                print(f"[audit] completed {i}/{len(rows)}")
    write_csv(args.out_csv, results)
    summary = {
        "rows": len(results),
        "condition": args.condition,
        "support_counts": dict(sorted({value: sum(1 for row in results if row["support_verdict"] == value) for value in SUPPORT_ALLOWED}.items())),
        "inference_counts": dict(sorted({value: sum(1 for row in results if row["inference_type"] == value) for value in INFERENCE_ALLOWED}.items())),
        "out_csv": str(args.out_csv),
    }
    args.out_csv.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
