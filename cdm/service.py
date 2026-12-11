"""Loads (or builds) the data, extracts decision records and builds the retrieval memory and temporal graph."""
import json, os
import pandas as pd
from .generator import generate, save
from .extraction import build_records
from .retrieval import Memory
from .graph import build_kg, graph_stats
from .rag import get_llm
from .knowledge import SYMPTOMS, LABS, DISEASES

class Service:
    def __init__(self, data_dir="data", n_patients=3000):
        raw = os.path.join(data_dir, "raw"); self.fb_path = os.path.join(data_dir, "feedback.json")
        if not os.path.exists(os.path.join(raw, "notes.json")):
            t, n, tr = generate(n_patients); save(raw, t, n, tr)
        names = ["patients", "encounters", "labs", "treatments", "outcomes", "clinicians"]
        self.tables = {k: pd.read_csv(os.path.join(raw, f"{k}.csv")) for k in names}
        self.tables["clinicians"]["retired_on"] = self.tables["clinicians"]["retired_on"].where(self.tables["clinicians"]["retired_on"].notna(), None)
        self.llm = get_llm()
        self.records = build_records(self.tables, json.load(open(os.path.join(raw, "notes.json"))), self.llm if self.llm.available and os.getenv("CDM_LLM_EXTRACT") else None)
        self.feedback = json.load(open(self.fb_path)) if os.path.exists(self.fb_path) else {}
        self.memory = Memory(self.records, feedback=self.feedback); self.kg = build_kg(self.records)
        self.by_patient = {}
        for r in self.records: self.by_patient.setdefault(r["patient_id"], []).append(r)

    def meta(self):
        return dict(diagnoses=list(DISEASES), symptoms=SYMPTOMS, labs={k: dict(low=v[0], high=v[1], unit=v[2]) for k, v in LABS.items()}, llm=self.llm.name,
                    stats=dict(patients=len(self.by_patient), records=len(self.records), graph=graph_stats(self.kg)))

    def patient_list(self, q="", limit=60):
        out = []
        for pid, rs in self.by_patient.items():
            if q and q.lower() not in pid.lower() and not any(q.lower() in r["chosen_diagnosis"].lower() for r in rs): continue
            out.append(dict(patient_id=pid, age=rs[-1]["age"], sex=rs[-1]["sex"], encounters=len(rs), last_dx=rs[-1]["chosen_diagnosis"], last_date=rs[-1]["date"]))
            if len(out) >= limit: break
        return out

    def patient(self, pid):
        rs = self.by_patient.get(pid)
        if not rs: return None
        last = rs[-1]
        return dict(patient_id=pid, sex=last["sex"], age=last["age"],
                    encounters=[dict(id=r["id"], date=r["date"], dx=r["chosen_diagnosis"], symptoms=r["symptoms"], labs=r["labs"], vitals=r["vitals"],
                                     retired=r["retired_clinician"], outcome=r["outcome"]["status"]) for r in rs],
                    suggested_query=dict(age=last["age"], sex=last["sex"], symptoms=last["symptoms"], labs=[dict(name=l["name"], value=l["value"]) for l in last["labs"]],
                                         history=last["history"], patient_id=pid))

    def add_feedback(self, rid, helpful):
        self.feedback[rid] = self.feedback.get(rid, 0) + (1 if helpful else -1)
        os.makedirs(os.path.dirname(self.fb_path), exist_ok=True); json.dump(self.feedback, open(self.fb_path, "w"))
        self.memory.feedback = self.feedback; return self.feedback[rid]
