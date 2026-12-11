import os, tempfile
import pytest
from fastapi.testclient import TestClient
from cdm.generator import generate
from cdm.extraction import build_records, evaluate_extraction
from cdm.retrieval import Memory, diagnosis_support, seq_sim
from cdm.rag import verify

@pytest.fixture(scope="module")
def world():
    t, n, tr = generate(600, seed=3); recs = build_records(t, n); return t, n, tr, recs

def test_data_is_coherent(world):
    t, _, _, recs = world
    assert (t["encounters"].groupby("patient_id")["date"].apply(lambda s: list(s) == sorted(s))).all()
    assert set(t["labs"]["flag"]) <= {"high", "low", "normal"}
    assert len(recs) == len(t["encounters"])

def test_extraction_matches_truth(world):
    _, _, tr, recs = world
    ev = evaluate_extraction(recs, tr)
    assert ev["diagnosis_accuracy"] > .95 and ev["rejected_f1"] > .95

def test_extraction_does_not_invent_reasoning():
    from cdm.extraction import extract_rule_based
    x = extract_rule_based("Progress note: 50M presented with cough and fever for 3 days. Impression: Influenza (fever with cough).", {})
    assert x["rejected_alternatives"] == [] and x["guideline"] is None

def test_temporal_similarity_respects_order():
    a = [dict(dx="A", days_before=300), dict(dx="B", days_before=50)]
    assert seq_sim(a, a) > seq_sim(a, a[::-1]) and seq_sim(None, a) is None

def test_retrieval_finds_right_diagnosis(world):
    _, _, _, recs = world; M = Memory(recs)
    res = M.search(dict(age=63, sex="M", symptoms=["chest pain", "shortness of breath", "nausea"], labs={"Troponin": .9}, history=[]), 8)
    assert next(iter(diagnosis_support(res))) == "Acute coronary syndrome"

def test_verifier_drops_unsupported_citations(world):
    _, _, _, recs = world; M = Memory(recs); res = M.search(dict(age=40, sex="F", symptoms=["fever", "cough"], labs=[], history=None), 5)
    text, rep = verify(f"Supported [{res[0]['id']}]. Made up claim [DR-99999].", res)
    assert "99999" not in text and not rep["all_citations_valid"]

def test_api_end_to_end():
    import cdm.api as api
    from cdm.service import Service
    with tempfile.TemporaryDirectory() as d:
        api.svc = Service(d, n_patients=500); c = TestClient(api.app)
        assert c.get("/api/meta").json()["stats"]["records"] > 0
        pid = c.get("/api/patients").json()[0]["patient_id"]; p = c.get(f"/api/patients/{pid}").json()
        r = c.post("/api/search", json=p["suggested_query"]).json(); assert r["cases"] and r["graph"]["nodes"]
        a = c.post("/api/answer", json=p["suggested_query"]).json(); assert a["answer"]["verification"]["all_citations_valid"]
        assert c.get(f"/api/records/{r['cases'][0]['id']}").status_code == 200
        assert c.post("/api/feedback", json=dict(record_id=r["cases"][0]["id"], helpful=True)).json()["net_feedback"] == 1
        assert c.post("/api/search", json=dict(age=40, symptoms=[])).status_code == 422
        api.svc = None
