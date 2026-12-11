"""Generates a clinically coherent synthetic hospital dataset, including physician notes that contain reasoning."""
import json, os, random
from datetime import date, timedelta
import pandas as pd
from .knowledge import DISEASES, TRAJECTORIES, LABS, SYMPTOMS, SYNONYMS, GUIDELINES, lab_flag

CLINICIANS = [("C01", "Iyer", "Pulmonology", "2024-06-30"), ("C02", "Khan", "Pulmonology", None), ("C03", "Nair", "Cardiology", "2024-03-31"),
              ("C04", "Joshi", "Cardiology", None), ("C05", "Reddy", "Medicine", None), ("C06", "Sen", "Medicine", "2025-01-31"),
              ("C07", "Das", "Endocrinology", "2024-09-30"), ("C08", "Menon", "Endocrinology", None), ("C09", "Bose", "Haematology", None),
              ("C10", "Rao", "Surgery", "2023-12-31"), ("C11", "Gupta", "Surgery", None), ("C12", "Ali", "Medicine", None)]
START, END = date(2021, 1, 1), date(2026, 11, 30)
REV_SYN = {}
for k, v in SYNONYMS.items(): REV_SYN.setdefault(v, []).append(k)

def _clip(x, lo, hi): return max(lo, min(hi, x))

def _pick_clinician(rng, spec, d):
    ok = [c for c in CLINICIANS if c[2] == spec and (c[3] is None or date.fromisoformat(c[3]) >= d)]
    return rng.choice(ok) if ok else rng.choice([c for c in CLINICIANS if c[3] is None])

def _gap(prev_dx, rng):
    return rng.randint(4, 20) if prev_dx == "Influenza" else rng.randint(40, 400)

def _hist_phrase(days):
    return f"{days} days ago" if days < 60 else f"{round(days / 30)} months ago"

def _rationale(dx, symptoms, labs, history):
    prof = DISEASES[dx]
    key = [s for s in symptoms if s in prof["symptoms"]][:2]
    ab = [f"{'raised' if f == 'high' else 'low'} {n}" for n, (_, f) in labs.items() if f != "normal" and n in prof["labs"]]
    text = " and ".join(key) if key else "the presenting picture"
    if ab: text += " with " + " and ".join(ab)
    if history: text += f", in a patient with prior {history[-1][0]}"
    return text

def _make_note(rng, enc, hist, rejected, participants, outcome, with_outcome):
    prof = DISEASES[enc["dx"]]
    syms = []
    for s in enc["symptoms"]:
        syms.append(rng.choice(REV_SYN[s]) if s in REV_SYN and rng.random() < .25 else s)
    sym_txt = ", ".join(syms[:-1]) + " and " + syms[-1] if len(syms) > 1 else syms[0]
    labs_txt = ", ".join(f"{n} {v:g} ({f})" for n, (v, f) in enc["labs"].items())
    v = enc["vitals"]
    parts = [f"{rng.choice(['Progress note', 'Admission note', 'Consult note'])}: {enc['age']}{enc['sex']} presented with {sym_txt} for {enc['sdays']} days.",
             f"Vitals: T {v['temp']:.1f}, HR {v['hr']}, BP {v['sbp']}, SpO2 {v['spo2']}%.", f"Labs: {labs_txt}." if labs_txt else "Labs: none available."]
    if hist: parts.append("History: " + ", ".join(f"prior {d} ({_hist_phrase(g)})" for d, g in hist) + ".")
    parts.append(f"{rng.choice(['Impression', 'Assessment', 'Working diagnosis'])}: {enc['dx']} ({enc['rationale']}).")
    for alt, why in rejected:
        parts.append(rng.choice([f"Considered {alt} but ruled out: {why}.", f"{alt} unlikely - {why}.", f"Differential {alt} excluded as {why}."]))
    parts.append(f"Plan: {', '.join(enc['treatments'])}" + (f" per {prof['guideline']}" if enc["cite_guideline"] else "") + ".")
    if len(participants) == 1: parts.append(f"Discussed with Dr {participants[0][1]} ({participants[0][2]}).")
    else: parts.append("MDT attended by " + " and ".join(f"Dr {p[1]} ({p[2]})" for p in participants) + ".")
    if with_outcome:
        parts.append(f"Outcome: {outcome['status']} in {outcome['days']} days; {'readmitted within 30 days' if outcome['readmitted'] else 'no readmission'}.")
    return " ".join(parts)

def generate(n_patients=3000, seed=7):
    rng = random.Random(seed)
    pats, encs, labs_rows, tx_rows, out_rows, notes, truth = [], [], [], [], [], [], []
    trajs, weights = zip(*TRAJECTORIES)
    plan = []
    for i in range(n_patients):
        t = rng.choices(trajs, weights)[0]
        gaps = [0] + [_gap(t[j - 1], rng) for j in range(1, len(t))]
        span = sum(gaps)
        latest = (END - START).days - span
        first = START + timedelta(days=rng.randint(0, latest))
        dates, d = [], first
        for g in gaps:
            d = d + timedelta(days=g); dates.append(d)
        plan.append((f"P{i + 1:05d}", t, dates))
    # encounter ids ordered by date so record ids read chronologically
    flat = sorted([(d, pid, j, t) for pid, t, ds in plan for j, d in enumerate(ds)], key=lambda x: (x[0], x[1]))
    eid_of = {(pid, j): f"E{k + 1:05d}" for k, (d, pid, j, t) in enumerate(flat)}
    patient_info = {}
    for pid, t, dates in plan:
        m, sd = DISEASES[t[0]]["age"]
        age0 = int(_clip(rng.gauss(m, sd), 18, 92)); sex = rng.choice("MF")
        patient_info[pid] = (age0, sex, t, dates)
        pats.append(dict(patient_id=pid, sex=sex, age_first=age0, pathway=" > ".join(t)))
    history = {pid: [] for pid in patient_info}
    for d, pid, j, t in flat:
        age0, sex, traj, dates = patient_info[pid]
        dx = traj[j]; prof = DISEASES[dx]
        age = age0 + (d - dates[0]).days // 365
        eid = eid_of[(pid, j)]
        syms = [s for s, p in prof["symptoms"].items() if rng.random() < p]
        while len(syms) < 2:
            c = rng.choice(list(prof["symptoms"]))
            if c not in syms: syms.append(c)
        if rng.random() < .25: syms.append(rng.choice([s for s in SYMPTOMS if s not in syms]))
        vit = {k: (round(_clip(rng.gauss(m, s), 30 if k != "spo2" else 70, 220 if k != "spo2" else 100), 1) if k == "temp" else int(_clip(rng.gauss(m, s), 40, 220 if k != "spo2" else 100)))
               for k, (m, s) in prof["vitals"].items()}
        labs = {}
        for name, (lo, hi, unit, nm) in LABS.items():
            inprof = name in prof["labs"]
            if rng.random() > (.95 if inprof else .55): continue
            m, s = prof["labs"][name] if inprof else (nm, nm * .1)
            val = round(max(0.01, rng.gauss(m, s)), 2); labs[name] = (val, lab_flag(name, val))
        sdays = max(1, round(rng.gauss(*prof["days"])))
        diff = prof["differential"][:]; rng.shuffle(diff)
        rejected = diff[:rng.choice([1, 1, 2])]
        if rng.random() < .10: rejected = []  # reasoning left undocumented in the note
        cite = rng.random() > .06
        clin = _pick_clinician(rng, prof["spec"], d)
        parts = [clin]
        if rng.random() < .45:
            other = rng.choice([c for c in CLINICIANS if c[0] != clin[0] and (c[3] is None or date.fromisoformat(c[3]) >= d)])
            parts.append(other)
        status = rng.choices(["recovered", "improved", "worsened"], [.75, .2, .05])[0]
        rec_days = max(2, round(rng.gauss(prof["days"][0] + 3, 2))) if dx != "Type 2 diabetes" else rng.randint(60, 150)
        readm = rng.random() < (.25 if dx == "Heart failure" else .08)
        outcome = dict(status=status, days=rec_days, readmitted=readm)
        hist = [(hd, (d - hdate).days) for hd, hdate in history[pid]]
        enc = dict(cite_guideline=cite, dx=dx, age=age, sex=sex, symptoms=syms, sdays=sdays, vitals=vit, labs=labs,
                   treatments=[t_ for t_ in prof["treatments"] if rng.random() > .15] or prof["treatments"][:1])
        enc["rationale"] = _rationale(dx, syms, labs, hist)
        with_out = rng.random() < .6
        text = _make_note(rng, enc, hist, rejected, parts, outcome, with_out)
        encs.append(dict(encounter_id=eid, patient_id=pid, date=d.isoformat(), age=age, sex=sex, department=prof["spec"], symptoms="|".join(syms),
                         symptom_days=sdays, **vit, final_dx=dx, icd=prof["icd"], clinician_id=clin[0]))
        for n, (v, f) in labs.items(): labs_rows.append(dict(encounter_id=eid, lab=n, value=v, unit=LABS[n][2], flag=f))
        for t_ in enc["treatments"]: tx_rows.append(dict(encounter_id=eid, drug=t_))
        out_rows.append(dict(encounter_id=eid, status=status, days=rec_days, readmitted=readm))
        notes.append(dict(encounter_id=eid, patient_id=pid, date=d.isoformat(), text=text))
        truth.append(dict(encounter_id=eid, dx=dx, rejected=[r[0] for r in rejected], guideline=prof["guideline"] if cite else None, participants=[p[0] for p in parts],
                          symptoms=sorted(syms), treatments=enc["treatments"], outcome_in_note=with_out))
        history[pid].append((dx, d))
    clin_df = pd.DataFrame([dict(clinician_id=c[0], name=f"Dr. {c[1]}", specialty=c[2], retired_on=c[3]) for c in CLINICIANS])
    return dict(patients=pd.DataFrame(pats), encounters=pd.DataFrame(encs), labs=pd.DataFrame(labs_rows), treatments=pd.DataFrame(tx_rows),
                outcomes=pd.DataFrame(out_rows), clinicians=clin_df), notes, truth

def save(out_dir, tables, notes, truth):
    os.makedirs(out_dir, exist_ok=True)
    for k, df in tables.items(): df.to_csv(os.path.join(out_dir, f"{k}.csv"), index=False)
    json.dump(notes, open(os.path.join(out_dir, "notes.json"), "w"))
    json.dump(truth, open(os.path.join(out_dir, "truth.json"), "w"))

if __name__ == "__main__":
    t, n, tr = generate(); save("data/raw", t, n, tr)
    print({k: len(v) for k, v in t.items()}, len(n)); print(n[5]["text"])
