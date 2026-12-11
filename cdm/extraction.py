"""Turns free-text notes into structured Decision Records (rule-based by default, LLM-assisted when available)."""
import json, re
from datetime import date
import pandas as pd
from .knowledge import DISEASES, SYNONYMS, SYMPTOMS, lab_flag
from .prompts import EXTRACTION_SYSTEM, EXTRACTION_USER

def _norm_dx(s):
    for name in DISEASES:
        if name.lower() in s.lower(): return name
    return s.strip()

def _norm_sym(s):
    s = s.strip()
    return SYNONYMS.get(s, s)

def extract_rule_based(text, directory):
    """directory maps clinician last name -> (clinician_id, specialty)."""
    out = dict(symptoms=[], chosen_diagnosis=None, rationale=None, rejected_alternatives=[], treatments=[], guideline=None,
               participants=[], outcome=None, source_spans=[])
    m = re.search(r"presented with (.+?) for (\d+) days", text)
    if m:
        out["symptoms"] = [_norm_sym(x) for x in re.split(r",\s*| and ", m.group(1)) if x.strip()]
        out["source_spans"].append(dict(field="symptoms", start=m.start(), end=m.end()))
    m = re.search(r"(?:Impression|Assessment|Working diagnosis): (.+?) \((.+?)\)\.", text)
    if m:
        out["chosen_diagnosis"] = _norm_dx(m.group(1)); out["rationale"] = m.group(2)
        out["source_spans"].append(dict(field="chosen_diagnosis", start=m.start(), end=m.end()))
    for sent in re.split(r"(?<=\.)\s+", text):
        alt = why = None
        for pat in (r"^Considered (.+?) but ruled out: (.+?)\.$", r"^(.+?) unlikely - (.+?)\.$", r"^Differential (.+?) excluded as (.+?)\.$"):
            mm = re.match(pat, sent)
            if mm: alt, why = mm.group(1), mm.group(2); break
        if alt:
            out["rejected_alternatives"].append(dict(diagnosis=alt, reason=why))
            s = text.find(sent); out["source_spans"].append(dict(field="rejected_alternatives", start=s, end=s + len(sent)))
    m = re.search(r"Plan: (.+?)(?: per ([A-Z0-9\-]+))?\.(?:\s|$)", text)
    if m: out["treatments"] = [x.strip() for x in m.group(1).split(",")]; out["guideline"] = m.group(2)
    for name, spec in re.findall(r"Dr (\w+) \(([A-Za-z]+)\)", text):
        if name in directory: out["participants"].append(dict(clinician_id=directory[name][0], name=f"Dr. {name}", specialty=spec))
    m = re.search(r"Outcome: (\w+) in (\d+) days; (no readmission|readmitted within 30 days)", text)
    if m: out["outcome"] = dict(status=m.group(1), days=int(m.group(2)), readmitted=m.group(3) != "no readmission")
    found = [bool(out["symptoms"]), bool(out["chosen_diagnosis"]), bool(out["rationale"]), bool(out["guideline"]), bool(out["participants"])]
    out["confidence"] = round(sum(found) / len(found), 2)
    return out

def extract(text, directory, llm=None):
    """LLM extraction when a provider is configured; otherwise (or on invalid JSON) fall back to rules."""
    base = extract_rule_based(text, directory)
    if llm is None or not getattr(llm, "available", False): return base
    try:
        raw = llm.complete(EXTRACTION_SYSTEM, EXTRACTION_USER.format(text=text))
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        for k in ("symptoms", "chosen_diagnosis", "rationale", "rejected_alternatives", "treatments", "guideline"):
            if data.get(k) not in (None, [], ""): base[k] = data[k]
        base["chosen_diagnosis"] = _norm_dx(base["chosen_diagnosis"] or "")
        base["extraction_source"] = "llm"
    except Exception:
        base["extraction_source"] = "rules (llm output invalid)"
    return base

def build_records(tables, notes, llm=None):
    enc = tables["encounters"].sort_values("date").reset_index(drop=True)
    clin = tables["clinicians"]
    directory = {r["name"].replace("Dr. ", ""): (r["clinician_id"], r["specialty"]) for _, r in clin.iterrows()}
    retired = {r["clinician_id"]: r["retired_on"] for _, r in clin.iterrows() if isinstance(r["retired_on"], str)}
    labs = tables["labs"].groupby("encounter_id"); outs = tables["outcomes"].set_index("encounter_id")
    note_by = {n["encounter_id"]: n for n in notes}
    hist = {}; records = []
    for _, e in enc.iterrows():
        eid = e["encounter_id"]; n = note_by[eid]
        x = extract(n["text"], directory, llm)
        d = date.fromisoformat(e["date"])
        history = [dict(dx=hd, days_before=(d - hdate).days) for hd, hdate in hist.get(e["patient_id"], [])]
        lab_rows = labs.get_group(eid).to_dict("records") if eid in labs.groups else []
        o = outs.loc[eid]
        outcome = x["outcome"] or dict(status=o["status"], days=int(o["days"]), readmitted=bool(o["readmitted"]))
        parts = x["participants"] or [dict(clinician_id=e["clinician_id"])]
        rec = dict(id="DR-" + eid[1:], encounter_id=eid, patient_id=e["patient_id"], date=e["date"], age=int(e["age"]), sex=e["sex"],
                   department=e["department"], symptoms=x["symptoms"], symptom_days=int(e["symptom_days"]),
                   vitals=dict(temp=float(e["temp"]), hr=int(e["hr"]), sbp=int(e["sbp"]), spo2=int(e["spo2"])),
                   labs=[dict(name=r["lab"], value=float(r["value"]), unit=r["unit"], flag=lab_flag(r["lab"], float(r["value"]))) for r in lab_rows],
                   history=history, chosen_diagnosis=x["chosen_diagnosis"], rationale=x["rationale"], rejected_alternatives=x["rejected_alternatives"],
                   treatments=x["treatments"], guideline=x["guideline"], participants=parts, outcome=outcome,
                   retired_clinician=any(p["clinician_id"] in retired for p in parts), extraction_confidence=x["confidence"],
                   source_spans=x["source_spans"], note_text=n["text"])
        records.append(rec)
        hist.setdefault(e["patient_id"], []).append((x["chosen_diagnosis"], d))
    return records

def _f1(pred, gold):
    pred, gold = set(pred), set(gold)
    if not pred and not gold: return 1.0, 1.0, 1.0
    tp = len(pred & gold); p = tp / len(pred) if pred else 0; r = tp / len(gold) if gold else 0
    return p, r, (2 * p * r / (p + r) if p + r else 0)

def evaluate_extraction(records, truth):
    t = {x["encounter_id"]: x for x in truth}; acc = dict(dx=[], guideline=[]); f = dict(symptoms=[], rejected=[], participants=[], treatments=[])
    for r in records:
        g = t[r["encounter_id"]]
        acc["dx"].append(r["chosen_diagnosis"] == g["dx"]); acc["guideline"].append(r["guideline"] == g["guideline"])
        f["symptoms"].append(_f1(r["symptoms"], g["symptoms"])[2]); f["rejected"].append(_f1([a["diagnosis"] for a in r["rejected_alternatives"]], g["rejected"])[2])
        f["participants"].append(_f1([p["clinician_id"] for p in r["participants"]], g["participants"])[2]); f["treatments"].append(_f1(r["treatments"], g["treatments"])[2])
    m = lambda v: round(sum(v) / len(v), 4)
    return {"diagnosis_accuracy": m(acc["dx"]), "guideline_accuracy": m(acc["guideline"]), **{f"{k}_f1": m(v) for k, v in f.items()}}
