# Clinical Decision Memory

An explainable clinical decision-memory system. It preserves **why** past diagnoses were made (reasoning, rejected alternatives, participants, guidelines, outcomes), stores them in a **temporal knowledge graph** plus a **vector index**, retrieves similar historical cases with a **hybrid temporal score**, and produces a **cited, verifiable RAG explanation**.

> Research prototype on synthetic data. Decision support only. It is not a medical device and does not diagnose.

## Quick start
```bash
pip install -r requirements.txt
uvicorn cdm.api:app --port 8000        # first start generates the synthetic dataset (about 5 seconds)
# open http://localhost:8000
python -m pytest -q tests              # 7 tests
python -m cdm.evaluate                 # reproduces the results below, writes results/
```
Optional LLM (otherwise a deterministic template writes the answer):
```bash
export ANTHROPIC_API_KEY=...           # or: export OLLAMA_MODEL=llama3.1
export CDM_LLM_EXTRACT=1               # also use the LLM for note extraction (falls back to rules on invalid JSON)
```

## Workflow
| Phase | Module | Work |
|---|---|---|
| 1. Data preparation | `generator.py`, `knowledge.py` | Clinically coherent synthetic EHR: patients, encounters, labs, treatments, outcomes, clinicians, and physician notes containing reasoning. Disease pathways (for example diabetes, then hypertensive crisis, then ACS) make event order meaningful. |
| 2. Knowledge extraction | `extraction.py`, `prompts.py` | Notes become structured Decision Records (diagnosis, rationale, rejected alternatives with reasons, participants, guideline, treatments) with source-text spans and a confidence score. Undocumented fields stay empty. |
| 3. Memory building | `retrieval.py`, `graph.py` | Vector index (TF-IDF + LSA) and a NetworkX temporal knowledge graph (Patient, Encounter-record, Symptom, Diagnosis, Treatment, Guideline, Clinician, Outcome; NEXT edges carry gap days). |
| 4. Query and retrieval | `retrieval.py` | Input: age, sex, symptoms, optional labs, optional ordered history. Hybrid search over all records. |
| 5. Scoring and reasoning | `retrieval.py`, `explain.py` | `score = 0.35 semantic + 0.30 overlap + 0.20 temporal + 0.10 demographics + 0.05 outcome`. Temporal = order-aware alignment of diagnosis histories weighted by time-gap similarity. Unknown history drops the temporal term and renormalises. Clinician feedback adjusts record weight. |
| 6. Explained output | `explain.py`, `rag.py`, `api.py`, `web/` | Diagnosis support, per-case score breakdown, evidence graph, "why not X?", discriminating tests, guideline passages, cited answer verified against retrieved IDs. |

## Input and output
**Input** (`POST /api/search`, `/api/answer`): `age`, `sex`, `symptoms[]`, `labs[]` (optional), `history[]` as `{dx, days_before}` (optional; `[]` means first presentation, omitted means unknown), `patient_id` (optional; excludes that patient's own records).

**Output:** `diagnosis_support`, `cases[]` (score and component breakdown, shared and unmatched findings, recorded reasoning, rejected alternatives, guideline), `why_not[]`, `graph`, and for `/api/answer` a verified text with citations.

## API
`GET /api/meta` · `GET /api/patients` · `GET /api/patients/{id}` · `POST /api/search` · `POST /api/answer` · `GET /api/records/{id}` · `GET /api/graph/patient/{id}` · `GET /api/graph/record/{id}` · `POST /api/feedback` (interactive docs at `/docs`)

## Evaluation (reproducible, seed 7)
Patient-level split: memory built from the training patients (3474 records); 880 test encounters used as queries (70% of their labs shown, prior history supplied). Extraction is scored against the generator's ground truth.

**Extraction:** diagnosis accuracy 1.0, guideline accuracy 1.0, symptoms F1 1.0, rejected-alternatives F1 1.0, participants F1 1.0, treatments F1 1.0.
**Citation validity of generated answers (template mode):** 1.0.

| Method | Top-1 | Top-3 | Hit@5 | MRR@10 | nDCG@5 |
|---|---|---|---|---|---|
| Keyword baseline (symptoms only) | 0.879 | 0.959 | 0.953 | 0.906 | 0.866 |
| Plain RAG (note-text embeddings) | 0.938 | 0.977 | 0.974 | 0.943 | 0.929 |
| Semantic only | 0.960 | 0.990 | 0.985 | 0.972 | 0.954 |
| Overlap only | 0.949 | 0.990 | 0.985 | 0.956 | 0.936 |
| Ours without temporal | 0.960 | 0.994 | 0.992 | 0.968 | 0.951 |
| Ours without semantic | 0.972 | 0.997 | 0.993 | 0.978 | 0.960 |
| Ours without overlap | 0.961 | 0.990 | 0.985 | 0.964 | 0.934 |
| Ours without demographics | 0.971 | 0.994 | 0.993 | 0.979 | 0.963 |
| Ours without outcome | 0.972 | 0.994 | 0.992 | 0.976 | 0.960 |
| Ours (full) | 0.967 | 0.993 | 0.993 | 0.978 | 0.963 |
| Ours (full), labs unavailable | 0.946 | 0.993 | 0.988 | 0.953 | 0.922 |
| History-known, labs unavailable: ours (full) | 0.993 | 0.996 | 0.993 | 0.988 | 0.977 |
| History-known, labs unavailable: without temporal | 0.943 | 0.996 | 0.993 | 0.947 | 0.920 |
| History-known, labs unavailable: keyword baseline | 0.882 | 0.971 | 0.964 | 0.902 | 0.860 |

The "History-known" rows use only test queries with prior history (280 queries) and no labs.

## Limitations (state these in your report)
- **Synthetic data.** Diseases are well separated, so accuracy is high for every method and differences between ablations are small (about 1 percentage point on the full set). The temporal term shows its clearest effect when labs are missing and history is known. Do not present these numbers as clinical performance.
- **Extraction scores are an upper bound.** The rule-based extractor is written against the generator's note styles, so near-perfect scores mainly show the pipeline works end to end. Real notes need the LLM extractor plus clinician-reviewed validation.
- **Reasoning text is synthetic.** No public dataset has labelled clinical reasoning.
- **Citation validity** in template mode is true by construction. Measure it again with a real LLM.
- Demographics and outcome terms did not improve accuracy here. They are kept for clinical plausibility and can be tuned or removed.
- Use only de-identified data. Real deployment needs ethics approval, privacy controls (HIPAA / DPDP), and prospective clinical validation.

## Using real data
Write a loader that returns the same tables and notes (see `cdm/generator.py::save` for the schema), for example from MIMIC-IV and MIMIC-IV-Note (credentialed PhysioNet access), then replace the rule-based extractor with `CDM_LLM_EXTRACT=1`. Swap the LSA index for a biomedical embedding model inside `Memory` if desired. The graph can be exported to Neo4j; see `cdm/graph.py` for the node and edge model.

## Layout
```
cdm/        knowledge, generator, extraction, retrieval, graph, explain, rag, evaluate, service, api
web/        single-page UI (timeline charts, evidence graph, explanation panel, decision record view)
tests/      pytest suite
results/    evaluation.json, evaluation.md
```
