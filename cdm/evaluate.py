"""Offline evaluation: patient-level train/test split, baselines and ablations."""
import json, math, os, random, sys
from .generator import generate
from .extraction import build_records, evaluate_extraction
from .retrieval import Memory, KeywordBaseline, PlainRAGBaseline, diagnosis_support
from .explain import explain
from .rag import template_answer, verify

def make_queries(test_records, by_patient, rng, n):
    qs = []
    for r in rng.sample(test_records, min(n, len(test_records))):
        labs = [dict(name=l["name"], value=l["value"]) for l in r["labs"] if rng.random() < .7]
        qs.append((dict(age=r["age"], sex=r["sex"], symptoms=r["symptoms"], labs=labs, history=r["history"]), r["chosen_diagnosis"]))
    return qs

def metrics(search, queries, k=8):
    top1 = top3 = hit5 = mrr = ndcg = 0.0
    for q, gold in queries:
        res = search(q); rank = list(diagnosis_support(res, k))
        top1 += rank[:1] == [gold]; top3 += gold in rank[:3]
        rel = [x["record"]["chosen_diagnosis"] == gold for x in res[:10]]
        hit5 += any(rel[:5]); mrr += next((1 / (i + 1) for i, v in enumerate(rel) if v), 0)
        dcg = sum(v / math.log2(i + 2) for i, v in enumerate(rel[:5])); ideal = sum(1 / math.log2(i + 2) for i in range(min(5, sum(rel[:10]) or 0)))
        ndcg += dcg / ideal if ideal else 0
    n = len(queries); f = lambda v: round(v / n, 4)
    return dict(top1_accuracy=f(top1), top3_accuracy=f(top3), hit_at_5=f(hit5), mrr_at_10=f(mrr), ndcg_at_5=f(ndcg))

def run(n_patients=3000, n_queries=1200, seed=7, out_dir="results"):
    rng = random.Random(seed)
    tables, notes, truth = generate(n_patients, seed); records = build_records(tables, notes)
    ext = evaluate_extraction(records, truth)
    pids = sorted({r["patient_id"] for r in records}); rng.shuffle(pids); test_p = set(pids[: int(.2 * len(pids))])
    train = [r for r in records if r["patient_id"] not in test_p]; test = [r for r in records if r["patient_id"] in test_p]
    M = Memory(train); queries = make_queries(test, None, rng, n_queries)
    full = lambda w=None, strip_labs=False: (lambda q: M.search(dict(q, labs=[]) if strip_labs else q, 10, weights=w))
    rows = {
        "Keyword baseline (symptoms only)": (lambda kb: (lambda q: kb.search(q, 10)))(KeywordBaseline(train)),
        "Plain RAG (note-text embeddings)": (lambda pb: (lambda q: pb.search(q, 10)))(PlainRAGBaseline(train)),
        "Semantic only": full(dict(semantic=1, overlap=0, temporal=0, demo=0, outcome=0)),
        "Overlap only": full(dict(semantic=0, overlap=1, temporal=0, demo=0, outcome=0)),
        "Ours without temporal": full(dict(temporal=0)), "Ours without semantic": full(dict(semantic=0)),
        "Ours without overlap": full(dict(overlap=0)), "Ours without demographics": full(dict(demo=0)),
        "Ours without outcome": full(dict(outcome=0)),
        "Ours (full)": full(), "Ours (full), labs unavailable": full(strip_labs=True),
    }
    results = {name: metrics(fn, queries) for name, fn in rows.items()}
    hard = [(dict(q, labs=[]), g) for q, g in queries if q["history"]]  # prior history known, no labs: where timelines should matter
    slice_ = {"History-known, labs unavailable: ours (full)": metrics(lambda q: M.search(q, 10), hard),
              "History-known, labs unavailable: without temporal": metrics(lambda q: M.search(q, 10, weights=dict(temporal=0)), hard),
              "History-known, labs unavailable: keyword baseline": metrics((lambda kb: (lambda q: kb.search(q, 10)))(KeywordBaseline(train)), hard)}
    results.update(slice_); n_hard = len(hard)
    ok = tot = dropped = 0
    for q, _ in queries[:200]:
        res = M.search(q, 8); e = explain(q, res); a = template_answer(e, res); _, rep = verify(a, res)
        ok += rep["all_citations_valid"]; tot += 1
    out = dict(config=dict(history_slice_queries=n_hard, patients=n_patients, train_records=len(train), test_queries=len(queries), seed=seed), extraction=ext, retrieval=results,
               citation_validity_template=round(ok / tot, 4))
    os.makedirs(out_dir, exist_ok=True); json.dump(out, open(os.path.join(out_dir, "evaluation.json"), "w"), indent=2)
    return out

def to_markdown(o):
    h = "| Method | Top-1 | Top-3 | Hit@5 | MRR@10 | nDCG@5 |\n|---|---|---|---|---|---|\n"
    return h + "\n".join(f"| {k} | " + " | ".join(f"{v[m]:.3f}" for m in ("top1_accuracy", "top3_accuracy", "hit_at_5", "mrr_at_10", "ndcg_at_5")) + " |" for k, v in o["retrieval"].items())

if __name__ == "__main__":
    o = run(); print(json.dumps(o["config"]), "\nExtraction:", o["extraction"], "\nCitation validity (template):", o["citation_validity_template"], "\n"); print(to_markdown(o))
    open("results/evaluation.md", "w").write(to_markdown(o))
