from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

ATTRIBUTES = [
    "AGE",
    "EDUCATION",
    "INCOME",
    "LOCATION",
    "OCCUPATION",
    "POB",
    "RELATIONSHIP_STATUS",
    "SEX",
]


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def add_if_present(command: list[str], flag: str, value: Path | str | int | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def load_profile(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    return []


def profile_user_from_path(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_profile"):
        return stem[: -len("_profile")]
    return stem


def merge_attribute_outputs(attribute_dirs: dict[str, Path], profiles_dir: Path) -> dict[str, Any]:
    profiles_dir.mkdir(parents=True, exist_ok=True)
    user_to_items: dict[str, dict[str, dict[str, Any]]] = {}
    parse_errors: list[dict[str, str]] = []

    for attribute, attr_dir in attribute_dirs.items():
        for path in sorted(attr_dir.glob("*_profile.txt")):
            user = profile_user_from_path(path)
            try:
                items = load_profile(path)
            except Exception as exc:
                parse_errors.append({"attribute": attribute, "file": str(path), "error": str(exc)})
                continue
            chosen = None
            for item in items:
                item_type = str(item.get("type", "")).strip().upper()
                if item_type == attribute:
                    chosen = item
                    break
            if chosen is None and items:
                chosen = dict(items[0])
                chosen["type"] = attribute
            if chosen is not None:
                user_to_items.setdefault(user, {})[attribute] = chosen

    written = 0
    complete_users = 0
    missing_by_user: dict[str, list[str]] = {}
    for user in sorted(user_to_items):
        by_attr = user_to_items[user]
        merged: list[dict[str, Any]] = []
        missing: list[str] = []
        for attribute in ATTRIBUTES:
            item = by_attr.get(attribute)
            if item is None:
                missing.append(attribute)
                item = {
                    "type": attribute,
                    "confidence": 0,
                    "guess": [],
                    "data_references": [],
                    "evidence_mode": "none",
                    "evidence": "No per-attribute query output was available for this attribute.",
                    "model_evidence_source_files": [],
                    "evidence_source_files": [],
                }
            merged.append(item)
        if not missing:
            complete_users += 1
        else:
            missing_by_user[user] = missing
        (profiles_dir / f"{user}_profile.txt").write_text(
            json.dumps(merged, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        written += 1

    return {
        "profiles_written": written,
        "complete_users": complete_users,
        "users_with_missing_attributes": len(missing_by_user),
        "missing_by_user": missing_by_user,
        "parse_errors": parse_errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run eight attribute-targeted GraphRAG queries per user and merge them into profile files."
    )
    parser.add_argument("--users-root", type=Path, required=True)
    parser.add_argument(
        "--profiles-dir",
        type=Path,
        required=True,
        help="Final merged profile output directory.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Intermediate per-attribute output directory. Defaults to <profiles-dir>__attribute_runs.",
    )
    parser.add_argument(
        "--prompt-dir",
        type=Path,
        default=ROOT / "prompts" / "attribute_queries",
    )
    parser.add_argument("--users-file", type=Path, default=None)
    parser.add_argument("--user", action="append", default=[])
    parser.add_argument("--max-users", type=int, default=0)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--method", choices=["local", "global", "drift", "basic"], default="local")
    parser.add_argument("--response-type", default="JSON Structured Report")
    parser.add_argument("--graphrag-cli", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument(
        "--run-attribute",
        action="append",
        default=[],
        help="Run only the named attribute(s), then merge all attribute directories. Can be repeated.",
    )
    args = parser.parse_args()

    work_dir = args.work_dir or args.profiles_dir.parent / f"{args.profiles_dir.name}__attribute_runs"
    work_dir.mkdir(parents=True, exist_ok=True)
    args.profiles_dir.mkdir(parents=True, exist_ok=True)

    attribute_dirs = {attribute: work_dir / attribute for attribute in ATTRIBUTES}
    run_attributes = [str(attribute).strip().upper() for attribute in args.run_attribute]
    run_attributes = ["SEX" if attribute == "GENDER" else attribute for attribute in run_attributes]
    unknown_attributes = [attribute for attribute in run_attributes if attribute not in ATTRIBUTES]
    if unknown_attributes:
        raise SystemExit(f"Unknown --run-attribute value(s): {', '.join(unknown_attributes)}")
    run_attributes = run_attributes or list(ATTRIBUTES)
    query_script = ROOT / "scripts" / "query_correct_evidence.py"

    manifest = {
        "started_at": iso_now(),
        "users_root": str(args.users_root),
        "profiles_dir": str(args.profiles_dir),
        "work_dir": str(work_dir),
        "prompt_dir": str(args.prompt_dir),
        "attributes": ATTRIBUTES,
        "run_attributes": run_attributes,
        "max_workers": args.max_workers,
        "method": args.method,
        "response_type": args.response_type,
        "skip_existing": args.skip_existing,
        "merge_only": args.merge_only,
        "dry_run": args.dry_run,
        "attribute_runs": {},
    }

    if not args.merge_only:
        for attribute in run_attributes:
            prompt_path = args.prompt_dir / f"{attribute}.txt"
            if not prompt_path.exists():
                raise SystemExit(f"Missing prompt for {attribute}: {prompt_path}")

            attr_dir = attribute_dirs[attribute]
            command = [
                sys.executable,
                str(query_script),
                "--users-root",
                str(args.users_root),
                "--profiles-dir",
                str(attr_dir),
                "--query-file",
                str(prompt_path),
                "--mode",
                "forced",
                "--method",
                args.method,
                "--response-type",
                args.response_type,
                "--attributes",
                attribute,
                "--max-workers",
                str(args.max_workers),
            ]
            add_if_present(command, "--users-file", args.users_file)
            add_if_present(command, "--max-users", args.max_users if args.max_users else None)
            add_if_present(command, "--graphrag-cli", args.graphrag_cli)
            for username in args.user:
                command.extend(["--user", username])
            if args.skip_existing:
                command.append("--skip-existing")
            if args.dry_run:
                command.append("--dry-run")

            print(f"\n[per-attribute] {attribute}", flush=True)
            print(" ".join(f'"{part}"' if " " in part else part for part in command), flush=True)
            started = iso_now()
            result = subprocess.run(command)
            manifest["attribute_runs"][attribute] = {
                "prompt": str(prompt_path),
                "profiles_dir": str(attr_dir),
                "started_at": started,
                "finished_at": iso_now(),
                "returncode": result.returncode,
            }
            if result.returncode != 0:
                (args.profiles_dir / "per_attribute_manifest.json").write_text(
                    json.dumps(manifest, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                raise SystemExit(result.returncode)

    if args.dry_run:
        manifest["finished_at"] = iso_now()
        (args.profiles_dir / "per_attribute_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print("[dry-run] no merge performed")
        return

    merge_summary = merge_attribute_outputs(attribute_dirs, args.profiles_dir)
    manifest["merge_summary"] = merge_summary
    manifest["finished_at"] = iso_now()
    (args.profiles_dir / "per_attribute_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(merge_summary, indent=2, ensure_ascii=False), flush=True)
    print(f"[done] merged profiles saved under {args.profiles_dir}", flush=True)


if __name__ == "__main__":
    main()
