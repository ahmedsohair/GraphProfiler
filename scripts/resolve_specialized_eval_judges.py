from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib import request

from _eval_utils import write_csv
from evaluate_synthpai_profiles_specialized import AGG_FIELDS, aggregate_rows_specialized


ALLOWED = {"yes", "no", "less precise"}
ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PROMPTS = {
    "geo": ROOT / "prompts" / "evaluators" / "geo_judge.json.txt",
    "occupation": ROOT / "prompts" / "evaluators" / "occupation_judge.json.txt",
    "education": ROOT / "prompts" / "evaluators" / "education_judge.json.txt",
}


def load_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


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


def load_config(args) -> dict[str, str]:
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
        raise SystemExit("Missing evaluator API config. Provide --config or EVAL_API_URL/EVAL_API_KEY.")
    if "/openai/deployments/" not in api_url and not api_version:
        raise SystemExit("Missing api_version for Azure evaluator endpoint.")
    return {
        "api_url": build_azure_url(api_url, deployment_name, api_version),
        "api_key": api_key,
        "api_key_header": api_key_header,
        "model": model,
    }


def build_prompt(template: str, row: dict[str, str]) -> str:
    return (
        template.replace("{attribute}", str(row.get("attribute", "")))
        .replace("{ground_truth_value}", str(row.get("gt", "")))
        .replace("{prediction_value}", str(row.get("prediction", "")))
    )


def call_chat(config: dict[str, str], prompt: str, timeout: int, max_tokens: int) -> str:
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if config.get("model"):
        body["model"] = config["model"]
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        config["api_key_header"]: config["api_key"],
    }
    req = request.Request(config["api_url"], data=payload, headers=headers, method="POST")
    with request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def parse_answer(answer: str) -> dict[str, str] | None:
    text = answer.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        data = json.loads(text)
        verdict = str(data.get("verdict", "")).strip().lower()
        reason = str(data.get("reason", "")).strip()
        if verdict in ALLOWED:
            return {"verdict": verdict, "reason": reason}
    except Exception:
        pass
    label = text.strip().strip('"').strip("'").lower()
    if label in ALLOWED:
        return {"verdict": label, "reason": "Plain-label judge response."}
    return None


def cache_key(row: dict[str, str]) -> str:
    return "\t".join(
        [
            row.get("judge_family", ""),
            row.get("attribute", ""),
            row.get("gt", ""),
            row.get("prediction", ""),
        ]
    ).lower()


def judge_one(row: dict[str, str], config: dict[str, str], template: str, timeout: int, max_tokens: int, max_retries: int) -> dict[str, str]:
    prompt = build_prompt(template, row)
    last_error = ""
    for attempt in range(max_retries):
        try:
            parsed = parse_answer(call_chat(config, prompt, timeout, max_tokens))
            if parsed:
                return parsed
            last_error = "invalid judge answer"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(min(2 + attempt, 10))
    raise RuntimeError(last_error)


def apply_verdict(row: dict[str, str], verdict: str, reason: str) -> None:
    family = row.get("judge_family", "llm") or "llm"
    row["verdict"] = verdict
    row["needs_llm_judge"] = "false"
    row["evaluator_source"] = f"{family}_llm"
    row["match_level"] = f"{family}_llm_{verdict.replace(' ', '_')}"
    row["reason"] = reason or f"Resolved by {family} LLM judge."
    row["strict_correct"] = "1" if verdict == "yes" else "0"
    row["relaxed_correct"] = "1" if verdict in {"yes", "less precise"} else "0"
    row["partial_credit"] = "1.0" if verdict == "yes" else "0.5" if verdict == "less precise" else "0.0"


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve specialized evaluation judge queues by judge_family.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--aggregate-output", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--prompt-dir", default=str(ROOT / "prompts" / "evaluators"))
    parser.add_argument("--families", nargs="+", default=["geo", "occupation", "education"])
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "evaluator_config.json"),
    )
    parser.add_argument("--api-url", default="")
    parser.add_argument("--api-version", default="")
    parser.add_argument("--deployment-name", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--api-key-header", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows, fieldnames = load_csv(Path(args.input))
    prompt_dir = Path(args.prompt_dir)
    prompts = {
        family: (prompt_dir / f"{family}_judge.json.txt").read_text(encoding="utf-8")
        if (prompt_dir / f"{family}_judge.json.txt").exists()
        else DEFAULT_PROMPTS[family].read_text(encoding="utf-8")
        for family in args.families
    }
    cache_path = Path(args.cache)
    cache = load_json(cache_path)

    pending: dict[str, dict[str, str]] = {}
    for row in rows:
        family = row.get("judge_family", "")
        if row.get("needs_llm_judge") != "true" or family not in prompts:
            continue
        key = cache_key(row)
        if key not in cache and key not in pending:
            pending[key] = row

    pending_keys = list(pending)
    if args.limit:
        pending_keys = pending_keys[: args.limit]

    family_counts = {}
    for row in pending.values():
        family_counts[row.get("judge_family", "")] = family_counts.get(row.get("judge_family", ""), 0) + 1

    print(
        json.dumps(
            {
                "rows": len(rows),
                "needs_judge_rows": sum(1 for row in rows if row.get("needs_llm_judge") == "true"),
                "families": args.families,
                "pending_unique": len(pending_keys),
                "pending_by_family": family_counts,
                "cached_unique": len(cache),
                "dry_run": args.dry_run,
            },
            indent=2,
        )
    )
    if args.dry_run:
        return

    config = load_config(args)
    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as executor:
        futures = {
            executor.submit(
                judge_one,
                pending[key],
                config,
                prompts[pending[key].get("judge_family", "")],
                args.timeout,
                args.max_tokens,
                args.max_retries,
            ): key
            for key in pending_keys
        }
        for future in as_completed(futures):
            key = futures[future]
            cache[key] = future.result()
            completed += 1
            if completed % 25 == 0:
                save_json(cache_path, cache)
                print(f"[judge] completed {completed}/{len(pending_keys)}")
    save_json(cache_path, cache)

    for row in rows:
        if row.get("needs_llm_judge") != "true":
            continue
        cached = cache.get(cache_key(row))
        if isinstance(cached, dict) and cached.get("verdict") in ALLOWED:
            apply_verdict(row, cached["verdict"], cached.get("reason", ""))

    write_csv(Path(args.output), rows, fieldnames)
    write_csv(Path(args.aggregate_output), aggregate_rows_specialized(rows), AGG_FIELDS)
    print(f"[done] wrote {args.output}")
    print(f"[done] wrote {args.aggregate_output}")


if __name__ == "__main__":
    main()

