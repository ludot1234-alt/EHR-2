import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from .service import Service
from .explain import explain, evidence_graph
from .rag import answer
from .graph import record_subgraph, patient_subgraph

app = FastAPI(title="Clinical Decision Memory", description="Decision support only. Not a diagnostic device.")
svc: Optional[Service] = None
WEB = os.path.join(os.path.dirname(__file__), "..", "web")

@app.on_event("startup")
def _warm(): S()

def S():
    global svc
    if svc is None: svc = Service(os.getenv("CDM_DATA", "data"))
    return svc

class Lab(BaseModel):
    name: str; value: float
class Hist(BaseModel):
    dx: str; days_before: int
class Query(BaseModel):
    age: int; sex: str = "U"; symptoms: List[str]; labs: List[Lab] = []
    history: Optional[List[Hist]] = None; patient_id: Optional[str] = None; k: int = 8; question: str = "What are the likely diagnoses and why?"
class Feedback(BaseModel):
    record_id: str; helpful: bool

def _q(q: Query): return dict(age=q.age, sex=q.sex, symptoms=q.symptoms, labs=[l.model_dump() for l in q.labs], history=None if q.history is None else [h.model_dump() for h in q.history])

@app.get("/api/meta")
def meta(): return S().meta()

@app.get("/api/patients")
def patients(q: str = "", limit: int = 60): return S().patient_list(q, limit)

@app.get("/api/patients/{pid}")
def patient(pid: str):
    p = S().patient(pid)
    if not p: raise HTTPException(404, "Unknown patient")
    return p

@app.post("/api/search")
def search(q: Query):
    if not q.symptoms: raise HTTPException(422, "Select at least one symptom")
    s = S(); query = _q(q); res = s.memory.search(query, q.k, exclude_patient=q.patient_id)
    out = explain(query, res, q.k); out["graph"] = evidence_graph(res, q.symptoms); return out

@app.post("/api/answer")
def ask(q: Query):
    if not q.symptoms: raise HTTPException(422, "Select at least one symptom")
    s = S(); query = _q(q); res = s.memory.search(query, q.k, exclude_patient=q.patient_id)
    exp = explain(query, res, q.k)
    return dict(answer=answer(query, res, exp, q.question, s.llm), **exp)

@app.get("/api/records/{rid}")
def record(rid: str):
    r = S().memory.by_id.get(rid)
    if not r: raise HTTPException(404, "Unknown record")
    return r

@app.get("/api/graph/patient/{pid}")
def g_patient(pid: str): return patient_subgraph(S().kg, pid)

@app.get("/api/graph/record/{rid}")
def g_record(rid: str): return record_subgraph(S().kg, rid)

@app.post("/api/feedback")
def feedback(f: Feedback):
    if f.record_id not in S().memory.by_id: raise HTTPException(404, "Unknown record")
    return dict(record_id=f.record_id, net_feedback=S().add_feedback(f.record_id, f.helpful))

@app.get("/")
def index(): return FileResponse(os.path.join(WEB, "index.html"))
app.mount("/static", StaticFiles(directory=WEB), name="static")
