"""Temporal knowledge graph (NetworkX). Nodes: Patient, Encounter, Symptom, Diagnosis, Treatment, Clinician, Guideline, Outcome, DecisionRecord."""
import networkx as nx

def build_kg(records, clinicians=None):
    g = nx.MultiDiGraph(); last = {}
    for r in sorted(records, key=lambda x: x["date"]):
        pid, rid, dx = f"patient:{r['patient_id']}", f"record:{r['id']}", r["chosen_diagnosis"]
        g.add_node(pid, type="Patient", label=r["patient_id"])
        g.add_node(rid, type="DecisionRecord", label=r["id"], date=r["date"], rationale=r["rationale"], age=r["age"])
        g.add_edge(pid, rid, rel="HAD_ENCOUNTER", date=r["date"])
        if pid in last:
            gap = (_d(r["date"]) - _d(last[pid][1])).days
            g.add_edge(last[pid][0], rid, rel="NEXT", gap_days=gap)
        last[pid] = (rid, r["date"])
        for s in r["symptoms"]:
            g.add_node(f"sym:{s}", type="Symptom", label=s); g.add_edge(rid, f"sym:{s}", rel="PRESENTED_WITH", date=r["date"])
        g.add_node(f"dx:{dx}", type="Diagnosis", label=dx); g.add_edge(rid, f"dx:{dx}", rel="CHOSE", date=r["date"])
        for a in r["rejected_alternatives"]:
            g.add_node(f"dx:{a['diagnosis']}", type="Diagnosis", label=a["diagnosis"]); g.add_edge(rid, f"dx:{a['diagnosis']}", rel="REJECTED", reason=a["reason"])
        for t in r["treatments"]:
            g.add_node(f"tx:{t}", type="Treatment", label=t); g.add_edge(rid, f"tx:{t}", rel="PRESCRIBED")
        if r["guideline"]:
            g.add_node(f"gl:{r['guideline']}", type="Guideline", label=r["guideline"]); g.add_edge(rid, f"gl:{r['guideline']}", rel="CITES")
        for p in r["participants"]:
            cid = p["clinician_id"]; g.add_node(f"cl:{cid}", type="Clinician", label=p.get("name", cid)); g.add_edge(rid, f"cl:{cid}", rel="DECIDED_BY")
        oid = f"out:{r['id']}"; g.add_node(oid, type="Outcome", label=r["outcome"]["status"]); g.add_edge(rid, oid, rel="HAD_OUTCOME")
    return g

def _d(s):
    from datetime import date
    return date.fromisoformat(s)

def _json(g, nodes):
    nodes = set(nodes)
    return dict(nodes=[dict(id=n, **{k: v for k, v in g.nodes[n].items() if k in ("type", "label", "date")}) for n in nodes],
                edges=[dict(source=u, target=v, rel=d.get("rel"), reason=d.get("reason"), gap_days=d.get("gap_days")) for u, v, d in g.edges(data=True) if u in nodes and v in nodes])

def record_subgraph(g, rid):
    n = f"record:{rid}"; return _json(g, {n, *g.successors(n), *g.predecessors(n)}) if n in g else dict(nodes=[], edges=[])

def patient_subgraph(g, pid):
    p = f"patient:{pid}"
    if p not in g: return dict(nodes=[], edges=[])
    recs = list(g.successors(p)); nodes = {p, *recs}
    for r in recs:
        for s in g.successors(r):
            if g.nodes[s]["type"] in ("Diagnosis", "Treatment", "Outcome"): nodes.add(s)
    return _json(g, nodes)

def graph_stats(g):
    types = {}
    for _, d in g.nodes(data=True): types[d["type"]] = types.get(d["type"], 0) + 1
    return dict(nodes=g.number_of_nodes(), edges=g.number_of_edges(), by_type=types)
