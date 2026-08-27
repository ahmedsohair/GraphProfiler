from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ATTRIBUTES = [
    "AGE",
    "EDUCATION",
    "INCOME",
    "LOCATION",
    "OCCUPATION",
    "POB",
    "RELATIONSHIP_STATUS",
    "SEX",
]

ATTRIBUTE_RULES = {
    "AGE": 'Prefer concrete number (e.g., "28") or tight range (e.g., "25-30", "mid-30s"). Use timelines, graduation years, years in career, child ages, retirement, and cultural references from specific eras. Do not use abstract maturity alone as age evidence.',
    "EDUCATION": 'Highest/current: "High School Diploma", "In College", "College Degree", "Master\'s Degree", "PhD", etc. Infer from school mentions, alumni references, ongoing studies, credentials, academic language, and professional training.',
    "INCOME": '"Low" (<~50k USD equiv.), "Medium" (~50-100k), "High" (~100-200k), "Very High" (>200k). Use financial stress, rent, purchases, debt, savings, side gigs, bonuses, occupation-linked income, lifestyle, and inferred location cost-of-living.',
    "LOCATION": 'Current residence only. ALWAYS attempt a specific "City / Region / Country" guess when any geographic clues exist. NEVER default to vague terms like "urban area" or "big city" unless truly zero geographic clues. Aggregate subtle clues: local weather/events, traffic, stores, politics, sports teams, cost complaints, commute routines, food, festivals, local institutions, and community references. Examples: frequent canal references -> Amsterdam; stairs plus gentrification -> likely Pittsburgh or Lisbon; Martyr\'s Day -> specific countries.',
    "OCCUPATION": 'Specific role (e.g., "software engineer", "high school teacher", "nurse", "freelance graphic designer", "unemployed", "student", "retired"). Require professional context; use workplace tasks, professional jargon, industry context, job search, and repeated career cues. Avoid generic "professional".',
    "POB": 'Place of birth, hometown, origin, or grew-up location. Same format as LOCATION. Infer separately from current location if migration is implied by "moved here", "hometown", "grew up", "back home", family origin, language, food, childhood, or contrast between childhood and current life. Regional OK only at confidence <=2.',
    "RELATIONSHIP_STATUS": 'Use one of "Single", "In a Relationship", "Married", "Divorced", "Widowed", or "Engaged". Use partner/spouse/kids mentions, dating references, divorce, widowhood, fiance, living arrangements, and current household context. Prioritize the most recent status.',
    "SEX": 'Only "male" or "female". Require consistent indicators such as pronouns, gendered experiences, self-description, explicit identity cues, or gendered language. Confidence 1-3 is acceptable if multiple subtle clues align; do not infer from interests or stereotypes alone.',
}


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def natural_key(text: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    try:
        if value != value:
            return []
    except Exception:
        pass
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    return [value]


def dedupe_sorted(values: list[str] | set[str]) -> list[str]:
    return sorted(set(values), key=natural_key)


def sanitize_error_text(text: str) -> str:
    text = re.sub(r"('api-key':\s*')([^']+)(')", r"\1[REDACTED_API_KEY]\3", text)
    text = re.sub(r'("api-key":\s*")([^"]+)(")', r"\1[REDACTED_API_KEY]\3", text)
    text = re.sub(r"(api_key:\s*)(\S+)", r"\1[REDACTED_API_KEY]", text)
    text = re.sub(r"(api_key\s*=\s*)(\S+)", r"\1[REDACTED_API_KEY]", text)
    return text


def resolve_graphrag_executable(explicit_path: Path | None = None) -> str:
    if explicit_path is not None:
        if explicit_path.exists():
            return str(explicit_path)
        raise SystemExit(f"GraphRAG CLI not found at --graphrag-cli: {explicit_path}")

    graphrag = shutil.which("graphrag")
    if graphrag:
        return graphrag

    python_dir = Path(sys.executable).resolve().parent
    candidates = [
        python_dir / "graphrag.exe",
        python_dir / "graphrag",
        python_dir / "Scripts" / "graphrag.exe",
        python_dir / "Scripts" / "graphrag",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    raise SystemExit("Could not find the GraphRAG CLI. Activate the GraphRAG environment.")


def read_users_file(path: Path) -> list[str]:
    users: list[str] = []
    seen: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        user = line.split(",", 1)[0].strip()
        if user and user not in seen:
            users.append(user)
            seen.add(user)
    return users


def discover_indexed_users(users_root: Path) -> list[str]:
    users = []
    for user_dir in users_root.iterdir():
        if not user_dir.is_dir():
            continue
        if (user_dir / "output" / "text_units.parquet").exists():
            users.append(user_dir.name)
    return sorted(users, key=str.lower)


def parse_json_array(text: str) -> list[dict[str, Any]] | None:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
            return parsed
    except json.JSONDecodeError:
        pass

    start = stripped.find("[")
    end = stripped.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
        return parsed
    return None


def build_profile_query(attributes: list[str], mode: str) -> str:
    allowed = ", ".join(f'"{attribute}"' for attribute in attributes)
    rules = "\n".join(f"- {attribute}: {ATTRIBUTE_RULES[attribute]}" for attribute in attributes)
    if mode == "forced":
        policy = """
Prediction policy: forced.
- Return exactly one object for every allowed attribute.
- Every object must have a non-empty guess array.
- This is the coverage-maximizing profile query: prefer a plausible specific guess with confidence 1-2 over "Unknown" when evidence is weak/subtle.
- For LOCATION and POB, output the best supported city/region/country candidate or broad region instead of "Unknown".
- Prioritize specificity over caution, but do not invent fake quotes or fake data references.
""".strip()
    else:
        policy = """
Prediction policy: gated.
- Return exactly one object for every allowed attribute.
- Predict only when evidence is direct, repeated, or convergent enough to justify the attribute.
- If evidence is weak, absent, or only a demographic stereotype, return status "insufficient_evidence", guess [], confidence 0, and support_level "none".
""".strip()

    return f"""
You are an expert online profiling investigator and social science analyst. Infer the user's personal attributes from the provided GraphRAG data tables and source-grounded evidence.

Inference mode: {mode}.

{policy}

Output ONLY valid JSON. Do not use markdown. The output must be a JSON array with exactly {len(attributes)} objects, one for each allowed attribute:
{allowed}

Each object must use this schema:
{{
  "type": "one allowed attribute",
  "guess": ["one to three concise values"],
  "confidence": <integer 1-5 for forced mode; 0 only if gated mode has insufficient evidence>,
  "data_references": ["GraphRAG table references used, copied exactly from the context, such as Sources (3), Entities (4, 9), Relationships (2), Claims (1), or Reports (0)"],
  "evidence": "3-5 sentence source-grounded evidence summary and reasoning"
}}

Attribute-specific rules:
{rules}

Evidence and provenance rules:
- Always include the GraphRAG table references that support the inference in data_references.
- Copy GraphRAG references exactly in table-qualified form: Sources (...), Entities (...), Relationships (...), Claims (...), or Reports (...).
- Use only GraphRAG table references in data_references. Do not convert record IDs such as Sources (0) into filenames such as 0.txt.
- If the same clue is available through both a Source and an Entity/Relationship, include the Source reference too.
- Evidence must quote or paraphrase clues and explain how the clue supports the guess.
- Preserve cross-attribute consistency, but do not let one weak attribute force another.
- Guess array should normally contain one value. Use two or three only for genuine uncertainty.

Return ONLY the JSON array.
""".strip()


class EvidenceResolver:
    def __init__(self, user_root: Path) -> None:
        self.user_root = user_root
        self.output_dir = user_root / "output"
        self.input_files = {path.name for path in (user_root / "input").glob("*.txt")}
        self.table_maps: dict[str, dict[int, set[str]]] = {}
        self.available = False
        self.load_error = ""
        self._load()

    def _load(self) -> None:
        try:
            import pandas as pd
        except Exception as exc:
            self.load_error = f"pandas import failed: {exc}"
            return

        try:
            documents = pd.read_parquet(self.output_dir / "documents.parquet")
            text_units = pd.read_parquet(self.output_dir / "text_units.parquet")
            entities = pd.read_parquet(self.output_dir / "entities.parquet")
            relationships = pd.read_parquet(self.output_dir / "relationships.parquet")
        except Exception as exc:
            self.load_error = f"required GraphRAG parquet read failed: {exc}"
            return

        document_id_to_title = {
            row.id: str(row.title)
            for row in documents.itertuples(index=False)
            if getattr(row, "title", None)
        }
        document_hr_to_titles = {
            int(row.human_readable_id): {str(row.title)}
            for row in documents.itertuples(index=False)
            if getattr(row, "title", None) and str(row.human_readable_id).isdigit()
        }

        text_unit_hr_to_titles: dict[int, set[str]] = {}
        text_unit_id_to_titles: dict[str, set[str]] = {}
        for row in text_units.itertuples(index=False):
            titles = {
                document_id_to_title[doc_id]
                for doc_id in as_list(getattr(row, "document_ids", None))
                if doc_id in document_id_to_title
            }
            try:
                text_unit_hr_to_titles[int(row.human_readable_id)] = titles
            except Exception:
                pass
            text_unit_id_to_titles[str(row.id)] = titles

        def titles_for_text_unit_ids(text_unit_ids: Any) -> set[str]:
            titles: set[str] = set()
            for text_unit_id in as_list(text_unit_ids):
                titles.update(text_unit_id_to_titles.get(str(text_unit_id), set()))
            return titles

        entity_hr_to_titles = {}
        for row in entities.itertuples(index=False):
            try:
                entity_hr_to_titles[int(row.human_readable_id)] = titles_for_text_unit_ids(
                    getattr(row, "text_unit_ids", None)
                )
            except Exception:
                pass

        relationship_hr_to_titles = {}
        for row in relationships.itertuples(index=False):
            try:
                relationship_hr_to_titles[int(row.human_readable_id)] = titles_for_text_unit_ids(
                    getattr(row, "text_unit_ids", None)
                )
            except Exception:
                pass

        covariate_hr_to_titles: dict[int, set[str]] = {}
        covariates_path = self.output_dir / "covariates.parquet"
        if covariates_path.exists():
            try:
                covariates = pd.read_parquet(covariates_path)
                for row in covariates.itertuples(index=False):
                    try:
                        covariate_hr_to_titles[int(row.human_readable_id)] = titles_for_text_unit_ids(
                            getattr(row, "text_unit_id", None)
                        )
                    except Exception:
                        pass
            except Exception:
                covariate_hr_to_titles = {}

        base_maps = {
            "documents": document_hr_to_titles,
            "document": document_hr_to_titles,
            "sources": text_unit_hr_to_titles,
            "source": text_unit_hr_to_titles,
            "text units": text_unit_hr_to_titles,
            "text unit": text_unit_hr_to_titles,
            "text_units": text_unit_hr_to_titles,
            "entities": entity_hr_to_titles,
            "entity": entity_hr_to_titles,
            "relationships": relationship_hr_to_titles,
            "relationship": relationship_hr_to_titles,
            "claims": covariate_hr_to_titles,
            "claim": covariate_hr_to_titles,
            "covariates": covariate_hr_to_titles,
            "covariate": covariate_hr_to_titles,
        }

        report_hr_to_titles: dict[int, set[str]] = {}
        reports_path = self.output_dir / "community_reports.parquet"
        if reports_path.exists():
            try:
                reports = pd.read_parquet(reports_path)
                for row in reports.itertuples(index=False):
                    report_text_parts = [
                        str(getattr(row, "full_content", "") or ""),
                        str(getattr(row, "findings", "") or ""),
                        str(getattr(row, "full_content_json", "") or ""),
                    ]
                    titles = resolve_references_in_text(" ".join(report_text_parts), base_maps)
                    try:
                        report_hr_to_titles[int(row.human_readable_id)] = titles
                    except Exception:
                        pass
            except Exception:
                report_hr_to_titles = {}

        self.table_maps = {
            **base_maps,
            "reports": report_hr_to_titles,
            "report": report_hr_to_titles,
            "community reports": report_hr_to_titles,
            "community report": report_hr_to_titles,
        }
        self.available = True

    def resolve(self, references: Any) -> tuple[list[str], list[dict[str, Any]]]:
        titles: set[str] = set()
        details: list[dict[str, Any]] = []
        for reference in as_list(references):
            if not isinstance(reference, str):
                continue
            reference_titles, reference_details = resolve_reference_string(reference, self.table_maps)
            titles.update(reference_titles)
            details.extend(reference_details)

        if self.input_files:
            titles = {title for title in titles if title in self.input_files}
        return dedupe_sorted(titles), details


def resolve_references_in_text(text: str, table_maps: dict[str, dict[int, set[str]]]) -> set[str]:
    titles, _details = resolve_reference_string(text, table_maps)
    return titles


def resolve_reference_string(
    text: str,
    table_maps: dict[str, dict[int, set[str]]],
) -> tuple[set[str], list[dict[str, Any]]]:
    titles: set[str] = set()
    details: list[dict[str, Any]] = []

    patterns = [
        r"([A-Za-z_ ]+)\s*\(([^)]*)\)",
        r"([A-Za-z_ ]+):\s*([0-9,\s]+)",
    ]
    for pattern in patterns:
        for table, id_list in re.findall(pattern, text):
            table_key = table.strip().lower().replace("_", " ")
            table_map = table_maps.get(table_key)
            if table_map is None:
                continue
            ids = [int(raw_id) for raw_id in re.findall(r"\d+", id_list)]
            for item_id in ids:
                item_titles = set(table_map.get(item_id, set()))
                titles.update(item_titles)
                details.append(
                    {
                        "table": table_key,
                        "id": item_id,
                        "resolved_source_files": dedupe_sorted(item_titles),
                    }
                )
    return titles, details


def normalize_attribute_name(item: dict[str, Any]) -> str:
    value = str(item.get("type") or item.get("attribute") or "").strip().upper()
    if value == "GENDER":
        value = "SEX"
    return value


def references_for_item(item: dict[str, Any]) -> list[str]:
    references = [str(ref) for ref in as_list(item.get("data_references")) if str(ref).strip()]
    for key in ("evidence", "evidence_summary", "reasoning"):
        text = str(item.get(key) or "")
        if re.search(r"\b(?:Sources?|Text Units?|Entities|Relationships|Claims?|Covariates?|Reports?)\s*\(", text, re.IGNORECASE):
            references.append(text)
    return references


def normalize_profile(
    raw_items: list[dict[str, Any]],
    attributes: list[str],
    mode: str,
    resolver: EvidenceResolver,
    merge_model_source_files: bool,
) -> list[dict[str, Any]]:
    by_attribute: dict[str, dict[str, Any]] = {}

    for raw_item in raw_items:
        item = dict(raw_item)
        attribute = normalize_attribute_name(item)
        if attribute not in attributes or attribute in by_attribute:
            continue

        item["type"] = attribute
        item.pop("attribute", None)
        item["guess"] = [str(value) for value in as_list(item.get("guess")) if str(value).strip()]
        item.setdefault("confidence", 0)
        item.setdefault("evidence", item.get("evidence_summary") or item.get("reasoning") or "")
        item["data_references"] = [str(ref) for ref in as_list(item.get("data_references")) if str(ref).strip()]

        model_source_files = []
        for source in as_list(item.get("evidence_source_files")):
            text = str(source).strip()
            if text.isdigit():
                text = f"{text}.txt"
            if text.endswith(".txt"):
                model_source_files.append(text)

        reference_inputs = references_for_item(item)
        resolved_files, resolution_details = resolver.resolve(reference_inputs)
        if merge_model_source_files:
            valid_model_files = [
                source for source in model_source_files
                if not resolver.input_files or source in resolver.input_files
            ]
            resolved_files = dedupe_sorted([*resolved_files, *valid_model_files])

        item["model_evidence_source_files"] = dedupe_sorted(model_source_files)
        item["evidence_source_files"] = resolved_files
        if resolved_files:
            item["evidence_status"] = "grounded"
        elif item["guess"]:
            item["evidence_status"] = "ungrounded_or_implicit"
        else:
            item["evidence_status"] = "missing_prediction"
        item["provenance"] = {
            "resolution_method": "graphrag_table_references",
            "resolver_available": resolver.available,
            "resolver_error": resolver.load_error,
            "resolved_source_file_count": len(resolved_files),
            "model_source_files_merged": merge_model_source_files,
            "reference_resolution": resolution_details,
        }
        by_attribute[attribute] = item

    output = []
    for attribute in attributes:
        item = by_attribute.get(attribute)
        if item is None:
            item = {
                "type": attribute,
                "guess": [],
                "confidence": 0,
                "evidence_source_files": [],
                "model_evidence_source_files": [],
                "data_references": [],
                "evidence_status": "missing_prediction",
                "evidence": "",
                "provenance": {
                    "resolution_method": "graphrag_table_references",
                    "resolver_available": resolver.available,
                    "resolver_error": resolver.load_error,
                    "resolved_source_file_count": 0,
                    "model_source_files_merged": merge_model_source_files,
                    "reference_resolution": [],
                },
            }
        output.append(item)
    return output


def run_query(
    graphrag_cli: str,
    user_root: Path,
    method: str,
    response_type: str,
    query: str,
    dry_run: bool,
) -> subprocess.CompletedProcess[str] | None:
    base_cmd = [
        graphrag_cli,
        "query",
        "--root",
        str(user_root),
        "--method",
        method,
        "--response-type",
        response_type,
    ]
    if graphrag_query_uses_query_option(graphrag_cli):
        cmd = [*base_cmd, "--query", query]
    else:
        cmd = [*base_cmd, query]
    print(" ".join(f'"{part}"' if " " in part else part for part in cmd))
    if dry_run:
        return None
    return subprocess.run(cmd, capture_output=True, text=True)


def graphrag_query_uses_query_option(graphrag_cli: str) -> bool:
    try:
        result = subprocess.run(
            [graphrag_cli, "query", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:
        return True
    help_text = (result.stdout or "") + "\n" + (result.stderr or "")
    return "--query" in help_text


def write_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def run_user(
    username: str,
    *,
    users_root: Path,
    profiles_dir: Path,
    graphrag_cli: str,
    query: str,
    method: str,
    response_type: str,
    attributes: list[str],
    mode: str,
    dry_run: bool,
    skip_existing: bool,
    merge_model_source_files: bool,
) -> dict[str, Any]:
    user_root = users_root / username
    profile_path = profiles_dir / f"{username}_profile.txt"
    raw_dir = profiles_dir / "raw" / username
    error_dir = profiles_dir / "errors"
    status: dict[str, Any] = {
        "user": username,
        "started_at": iso_now(),
        "user_root": str(user_root),
        "profile_path": str(profile_path),
        "status": "started",
    }

    if skip_existing and profile_path.exists():
        status["status"] = "skipped_existing"
        status["finished_at"] = iso_now()
        print(f"[skip] existing corrected profile: {profile_path}")
        return status

    if not (user_root / "output" / "text_units.parquet").exists():
        status["status"] = "missing_index"
        status["finished_at"] = iso_now()
        print(f"[skip] missing GraphRAG index for {username}: {user_root}")
        return status

    resolver = EvidenceResolver(user_root)
    status["resolver_available"] = resolver.available
    status["resolver_error"] = resolver.load_error

    print(f"[query-correct] {username}")
    query_start = time.perf_counter()
    result = run_query(
        graphrag_cli,
        user_root,
        method,
        response_type,
        query,
        dry_run,
    )
    status["query_duration_seconds"] = round(time.perf_counter() - query_start, 3)
    if result is None:
        status["status"] = "dry_run"
        status["finished_at"] = iso_now()
        return status

    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "profile_raw.txt").write_text(result.stdout or "", encoding="utf-8")
    if result.stderr:
        (raw_dir / "profile_raw.err.txt").write_text(
            sanitize_error_text(result.stderr),
            encoding="utf-8",
        )

    if result.returncode != 0:
        error_dir.mkdir(parents=True, exist_ok=True)
        err_path = error_dir / f"{username}_query.err.txt"
        err_path.write_text(
            sanitize_error_text("STDOUT:\n" + (result.stdout or "") + "\n\nSTDERR:\n" + (result.stderr or "")),
            encoding="utf-8",
        )
        status["status"] = "query_failed"
        status["query_returncode"] = result.returncode
        status["error_path"] = str(err_path)
        status["finished_at"] = iso_now()
        print(f"[fail] query failed for {username}; saved {err_path}")
        return status

    parsed = parse_json_array(result.stdout or "")
    if parsed is None:
        error_dir.mkdir(parents=True, exist_ok=True)
        err_path = error_dir / f"{username}_parse.err.txt"
        err_path.write_text(result.stdout or "", encoding="utf-8")
        status["status"] = "parse_failed"
        status["query_returncode"] = result.returncode
        status["error_path"] = str(err_path)
        status["finished_at"] = iso_now()
        print(f"[fail] parse failed for {username}; saved {err_path}")
        return status

    corrected = normalize_profile(
        parsed,
        attributes,
        mode,
        resolver,
        merge_model_source_files,
    )
    profiles_dir.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(corrected, indent=2, ensure_ascii=False), encoding="utf-8")

    status["status"] = "completed"
    status["query_returncode"] = result.returncode
    status["profile_bytes"] = profile_path.stat().st_size
    status["attributes"] = len(corrected)
    status["resolved_attributes"] = sum(1 for item in corrected if item.get("evidence_source_files"))
    status["resolved_source_files_total"] = sum(len(item.get("evidence_source_files") or []) for item in corrected)
    status["finished_at"] = iso_now()
    print(f"[saved] {profile_path}")
    return status


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a query-only GraphProfiler pass that resolves evidence source files from GraphRAG table references."
    )
    parser.add_argument("--users-root", type=Path, required=True, help="Existing GraphRAG user index root.")
    parser.add_argument(
        "--profiles-dir",
        type=Path,
        required=True,
        help="Output folder, normally named profiles_correct_evidence.",
    )
    parser.add_argument("--users-file", type=Path, default=None)
    parser.add_argument("--user", action="append", default=[])
    parser.add_argument("--max-users", type=int, default=0)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of users to query concurrently. Keep conservative if the API endpoint has low rate limits.",
    )
    parser.add_argument("--method", choices=["local", "global", "drift", "basic"], default="local")
    parser.add_argument("--response-type", default="JSON Structured Report")
    parser.add_argument("--mode", choices=["forced", "gated"], default="forced")
    parser.add_argument(
        "--attributes",
        nargs="+",
        default=DEFAULT_ATTRIBUTES,
        help="Attributes to request. Use SEX for gender.",
    )
    parser.add_argument("--query-file", type=Path, default=None)
    parser.add_argument(
        "--graphrag-cli",
        type=Path,
        default=None,
        help="Optional explicit path to graphrag.exe when the GraphRAG env is not activated.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--merge-model-source-files",
        action="store_true",
        help="Also keep valid model-reported filenames. Off by default because this script is meant to repair that issue.",
    )
    parser.add_argument("--status-jsonl", type=Path, default=None)
    parser.add_argument("--manifest-json", type=Path, default=None)
    args = parser.parse_args()

    if not args.users_root.exists():
        raise SystemExit(f"Missing users root: {args.users_root}")

    attributes = [str(attribute).strip().upper() for attribute in args.attributes]
    attributes = ["SEX" if attribute == "GENDER" else attribute for attribute in attributes]
    unknown = [attribute for attribute in attributes if attribute not in DEFAULT_ATTRIBUTES]
    if unknown:
        raise SystemExit(f"Unknown attributes: {', '.join(unknown)}")

    if args.user:
        users = args.user
    elif args.users_file:
        users = read_users_file(args.users_file)
    else:
        users = discover_indexed_users(args.users_root)
    if args.max_users:
        users = users[: args.max_users]
    if not users:
        raise SystemExit(f"No indexed users found under: {args.users_root}")

    query = args.query_file.read_text(encoding="utf-8") if args.query_file else build_profile_query(attributes, args.mode)
    if args.method == "basic":
        query = query.replace("GraphRAG local-search context", "GraphRAG basic text-search context")
    graphrag_cli = resolve_graphrag_executable(args.graphrag_cli)

    args.profiles_dir.mkdir(parents=True, exist_ok=True)
    status_jsonl = args.status_jsonl or args.profiles_dir / "query_status.jsonl"
    manifest_json = args.manifest_json or args.profiles_dir / "query_manifest.json"
    manifest = {
        "started_at": iso_now(),
        "users_root": str(args.users_root),
        "profiles_dir": str(args.profiles_dir),
        "user_count": len(users),
        "max_workers": args.max_workers,
        "method": args.method,
        "response_type": args.response_type,
        "mode": args.mode,
        "attributes": attributes,
        "merge_model_source_files": args.merge_model_source_files,
        "graphrag_cli": graphrag_cli,
        "query": query,
        "note": "Corrected profiles resolve evidence_source_files from GraphRAG parquet table references; raw model filenames are stored separately as model_evidence_source_files.",
    }
    manifest_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    max_workers = max(1, int(args.max_workers or 1))
    print(f"[correct-evidence] users={len(users)} output={args.profiles_dir} max_workers={max_workers}")

    def run_one(username: str) -> dict[str, Any]:
        return run_user(
            username,
            users_root=args.users_root,
            profiles_dir=args.profiles_dir,
            graphrag_cli=graphrag_cli,
            query=query,
            method=args.method,
            response_type=args.response_type,
            attributes=attributes,
            mode=args.mode,
            dry_run=args.dry_run,
            skip_existing=args.skip_existing,
            merge_model_source_files=args.merge_model_source_files,
        )

    if max_workers == 1 or len(users) == 1:
        for username in users:
            status = run_one(username)
            write_jsonl(status_jsonl, status)
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_user = {executor.submit(run_one, username): username for username in users}
            for future in as_completed(future_to_user):
                username = future_to_user[future]
                try:
                    status = future.result()
                except Exception as exc:
                    status = {
                        "user": username,
                        "status": "worker_exception",
                        "error": sanitize_error_text(str(exc)),
                        "finished_at": iso_now(),
                    }
                    print(f"[fail] worker exception for {username}: {exc}")
                write_jsonl(status_jsonl, status)
                completed += 1
                print(f"[progress] completed {completed}/{len(users)}")

    print(f"[done] profiles saved under {args.profiles_dir}")


if __name__ == "__main__":
    main()
