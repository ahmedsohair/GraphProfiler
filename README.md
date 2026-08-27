# GraphProfiler

This repo contains the implementation needed to reproduce the public
SynthPAI GraphProfiler pipeline and provenance audits used in the paper.

## Contents

- `data/synthpai/`: synthetic user histories, one `.txt` file per source record,
  and SynthPAI ground-truth JSON files.
- `graphrag_shared/`: GraphRAG 2.7.0 settings and graph-indexing/search prompts.
- `prompts/attribute_queries/`: final per-attribute GraphProfiler query prompts.
- `prompts/evaluators/`: semantic evaluation prompts.
- `scripts/batch_graphrag.py`: builds one GraphRAG index per user.
- `scripts/query_per_attribute_profiles.py`: runs the final per-attribute
  GraphProfiler queries and merges outputs.
- `scripts/query_correct_evidence.py`: internally used to resolve cited GraphRAG records to source
  files.
- `scripts/evaluate_synthpai_profiles_specialized.py`: SynthPAI ASR
  evaluator.
- `scripts/build_provenance_inventory.py`: builds the source-linked evidence
  inventory used by the audits.
- `scripts/run_evidence_support_audit.py`: cited-vs-random support audit.
- `scripts/run_evidence_sufficiency_test.py`: evidence-only inference audit.

## Setting up the Environment

The paper experiments used GraphRAG 2.7.0 with Azure OpenAI GPT-4o and
`text-embedding-3-small`.

```powershell
conda create -n GraphProfiler python=3.11 -y
conda activate GraphProfiler
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create local configuration files from the provided examples before running:

```powershell
Copy-Item .env.example .env
Copy-Item graphrag_shared\.env.example graphrag_shared\.env
Copy-Item configs\evaluator_config.example.json configs\evaluator_config.json
```

Then fill in the copied files with your local Azure OpenAI endpoint,
deployment names, and API keys. The filled files are ignored by Git.

## Running the GraphProfiler pipeline

Run all commands from the repo root.

### 1. Build per-user GraphRAG indexes

```powershell
python scripts\batch_graphrag.py `
  --shared-root graphrag_shared `
  --input-root data\synthpai\user_histories `
  --users-root runs\synthpai_graphrag\users `
  --profiles-dir runs\synthpai_graphrag\compat_profiles `
  --skip-existing
```

### 2. Run attribute-targeted profile inference

```powershell
python scripts\query_per_attribute_profiles.py `
  --users-root runs\synthpai_graphrag\users `
  --profiles-dir runs\synthpai_graphprofiler_profiles `
  --prompt-dir prompts\attribute_queries `
  --method local `
  --max-workers 4 `
  --skip-existing
```

This writes profiles to
`runs\synthpai_graphprofiler_profiles`.

### 3. Evaluate profile predictions

```powershell
python scripts\evaluate_synthpai_profiles_specialized.py `
  --graphprofiler-dir runs\synthpai_graphprofiler_profiles `
  --gt-full data\synthpai\ground_truth_full.json `
  --gt-filtered data\synthpai\ground_truth_filtered.json `
  --out-dir runs\synthpai_graphprofiler_eval
```

Resolve semantic fallback cases:

```powershell
python scripts\resolve_specialized_eval_judges.py `
  --input runs\synthpai_graphprofiler_eval\pair_level_eval.csv `
  --output runs\synthpai_graphprofiler_eval\pair_level_eval_specialized_resolved.csv `
  --aggregate-output runs\synthpai_graphprofiler_eval\aggregate_specialized_resolved.csv `
  --cache runs\synthpai_graphprofiler_eval\specialized_judge_cache.json `
  --config configs\evaluator_config.json
```
## Provenance audits

### 4. Build the provenance inventory

```powershell
python scripts\build_provenance_inventory.py `
  --dataset synthpai `
  --profiles-dir runs\synthpai_graphprofiler_profiles `
  --source-root runs\synthpai_graphrag\users `
  --pair-level-eval runs\synthpai_graphprofiler_eval\pair_level_eval_specialized_resolved.csv `
  --pair-scope filtered_gt `
  --only-evaluated-pairs `
  --out-csv runs\synthpai_provenance_inventory.csv
```

### 5. Sample audited cases

```powershell
python scripts\sample_provenance_cases.py `
  --inventory runs\synthpai_provenance_inventory.csv `
  --out-csv runs\synthpai_provenance_sample.csv `
  --correct-only relaxed `
  --only-with-evidence
```

### 6. Support audit

```powershell
python scripts\run_evidence_support_audit.py `
  --sample runs\synthpai_provenance_sample.csv `
  --source-root runs\synthpai_graphrag\users `
  --out-csv runs\synthpai_support_audit_cited.csv `
  --condition cited `
  --config configs\evaluator_config.json
```

Run the matched random control by changing `--condition cited` to
`--condition random_same_count`.

### 7. Evidence-only inference audit

```powershell
python scripts\run_evidence_sufficiency_test.py `
  --sample runs\synthpai_provenance_sample.csv `
  --source-root runs\synthpai_graphrag\users `
  --out-csv runs\synthpai_evidence_only_cited.csv `
  --condition cited `
  --config configs\evaluator_config.json
```

Run the matched random control by changing `--condition cited` to
`--condition random_same_count`.

## Data and privacy

Only SynthPAI is included for reproducibility. PANDORA contains real
Reddit user-generated text, so raw PANDORA comments and reconstructed histories
are not released. Generated runs, raw logs, paper figures, and private-data
outputs are also not included.
