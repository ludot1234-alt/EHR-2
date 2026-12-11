"""Explainability: score breakdown, 'why not X?' counterfactuals, discriminating tests, evidence graph."""
from collections import Counter
from .retrieval import diagnosis_support, normalise_query

def explain_case(x):
    c = x["components"]; r = x["record"]
    return dict(id=x["id"], score=round(x["score"], 3), components={k: (None if v is None else round(v, 3)) for k, v in c.items()},
                shared_symptoms=x["shared_symptoms"], query_only_symptoms=x["query_only_symptoms"], case_only_symptoms=x["case_only_symptoms"],
                shared_abnormal_labs=x["shared_abnormal_labs"], reasoning=r["rationale"], rejected=r["rejected_alternatives"],
                guideline=r["guideline"], retired_clinician=r["retired_clinician"])

def _lab_profile(results):
    c = Counter(); n = len(results) or 1
    for x in results:
        for l in x["record"]["labs"]:
            if l["flag"] != "normal": c[f"{l['name']} {l['flag']}"] += 1
    return {k: v / n for k, v in c.items()}

def why_not(query, results, top_dx):
    """For every competing diagnosis: which query findings its cases do not explain, what the top diagnosis's own cases
    recorded about ruling it out, and which lab would discriminate."""
    q = normalise_query(query); qs = set(q["symptoms"]); ql = {f"{l['name']} {l['flag']}" for l in q["labs"] if l["flag"] != "normal"}
    measured = {l["name"] for l in q["labs"]}
    by_dx = {}
    for x in results: by_dx.setdefault(x["record"]["chosen_diagnosis"], []).append(x)
    top_profile = _lab_profile(by_dx.get(top_dx, []))
    out = []
    for dx, xs in by_dx.items():
        if dx == top_dx: continue
        cover = set().union(*[set(x["record"]["symptoms"]) for x in xs])
        unexplained = sorted(qs - cover)
        ruled = [dict(case=x["id"], reason=a["reason"]) for x in by_dx.get(top_dx, []) for a in x["record"]["rejected_alternatives"] if a["diagnosis"] == dx][:2]
        prof = _lab_profile(xs)
        tests = sorted({k.split()[0] for k, v in top_profile.items() if v >= .5 and prof.get(k, 0) < .25 and k.split()[0] not in measured} |
                       {k.split()[0] for k, v in prof.items() if v >= .5 and top_profile.get(k, 0) < .25 and k.split()[0] not in measured})
        missing_labs = sorted(k for k, v in prof.items() if v >= .5 and k not in ql)
        out.append(dict(diagnosis=dx, unexplained_symptoms=unexplained, ruled_out_in_similar_cases=ruled, expected_labs_not_present=missing_labs,
                        suggested_tests=tests, n_cases=len(xs)))
    return out

def explain(query, results, k=8):
    sup = diagnosis_support(results, k); top = next(iter(sup), None)
    return dict(diagnosis_support={d: round(v, 3) for d, v in sup.items()}, top_diagnosis=top,
                cases=[explain_case(x) for x in results[:k]], why_not=why_not(query, results[:k], top) if top else [])

def evidence_graph(results, query_symptoms):
    nodes, edges = {}, set()
    def add(i, label, kind): nodes[i] = dict(id=i, label=label, type=kind)
    for x in results:
        r = x["record"]; rid = f"record:{r['id']}"; dx = f"dx:{r['chosen_diagnosis']}"
        add(rid, r["id"], "DecisionRecord"); add(dx, r["chosen_diagnosis"], "Diagnosis"); edges.add((rid, dx, "CHOSE"))
        for s in x["shared_symptoms"]: add(f"sym:{s}", s, "Symptom"); edges.add((f"sym:{s}", rid, "PRESENTED_WITH"))
        for t in r["treatments"][:2]: add(f"tx:{t}", t, "Treatment"); edges.add((dx, f"tx:{t}", "PRESCRIBED"))
        if r["guideline"]: add(f"gl:{r['guideline']}", r["guideline"], "Guideline"); edges.add((dx, f"gl:{r['guideline']}", "CITES"))
    return dict(nodes=list(nodes.values()), edges=[dict(source=a, target=b, rel=c) for a, b, c in edges])
