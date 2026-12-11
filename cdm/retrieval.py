"""Hybrid retrieval over decision records: semantic (LSA vector index) + weighted symptom/lab overlap + temporal sequence alignment
+ demographics + outcome quality."""
import math
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from .knowledge import lab_flag

DEFAULT_W = dict(semantic=.35, overlap=.30, temporal=.20, demo=.10, outcome=.05)
OUTCOME_Q = {"recovered": 1.0, "improved": .8, "unchanged": .5, "worsened": .3}

def _t(s): return s.replace(" ", "_")

def sym_tokens(symptoms): return [f"sym_{_t(s)}" for s in symptoms]

def lab_tokens(labs):
    return [f"lab_{l['name']}_{l['flag']}" for l in labs]

def normalise_query(q):
    labs = q.get("labs") or []
    if isinstance(labs, dict): labs = [dict(name=k, value=v) for k, v in labs.items()]
    labs = [dict(name=l["name"], value=l["value"], flag=lab_flag(l["name"], float(l["value"]))) for l in labs]
    return dict(age=int(q.get("age", 50)), sex=q.get("sex") or "U", symptoms=list(q.get("symptoms") or []), labs=labs, history=q.get("history"))

def token_weight(tok): return .25 if tok.startswith("lab_") and tok.endswith("_normal") else 1.0

def doc_tokens(r, with_hist=True):
    toks = sym_tokens(r["symptoms"]) + lab_tokens(r["labs"]) + [f"age_{min(r['age'] // 10, 9)}"]
    if with_hist: toks += [f"hist_{_t(h['dx'])}" for h in r["history"]]
    return toks

def seq_sim(a, b):
    """Order-aware similarity of two diagnosis histories. a = query history (None means unknown), b = case history.
    Matching diagnoses must appear in the same order; matches are weighted by how similar their time gaps are."""
    if a is None: return None
    if not a and not b: return 1.0
    if not a or not b: return .3
    n, m = len(a), len(b); dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            w = math.exp(-abs(a[i - 1]["days_before"] - b[j - 1]["days_before"]) / 200) if a[i - 1]["dx"] == b[j - 1]["dx"] else 0.0
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] + w)
    return dp[n][m] / max(n, m)

def outcome_quality(o): return max(0.0, OUTCOME_Q.get(o["status"], .5) - (.2 if o["readmitted"] else 0))

def diagnosis_support(results, k=8):
    top = results[:k]; tot = sum(r["score"] for r in top) or 1.0; d = {}
    for r in top:
        dx = r["record"]["chosen_diagnosis"]; d[dx] = d.get(dx, 0) + r["score"] / tot
    return dict(sorted(d.items(), key=lambda t: -t[1]))

class Memory:
    def __init__(self, records, n_components=48, feedback=None):
        self.records = records; self.by_id = {r["id"]: r for r in records}; self.feedback = feedback or {}
        docs = [" ".join(doc_tokens(r)) for r in records]
        self.vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None, sublinear_tf=True)
        X = self.vec.fit_transform(docs)
        self.svd = TruncatedSVD(min(n_components, X.shape[1] - 1), random_state=0)
        self.E = normalize(self.svd.fit_transform(X))  # the vector index
        self.vocab = {}
        for r in records:
            for t in doc_tokens(r, False): self.vocab.setdefault(t, len(self.vocab))
        self.W = np.zeros(len(self.vocab))
        for t, i in self.vocab.items(): self.W[i] = token_weight(t)
        rows, cols = [], []
        for ri, r in enumerate(records):
            for t in set(sym_tokens(r["symptoms"]) + lab_tokens(r["labs"])): rows.append(ri); cols.append(self.vocab[t])
        self.B = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(records), len(self.vocab)))
        self.size = self.B @ self.W
        self.ages = np.array([r["age"] for r in records]); self.sexes = np.array([r["sex"] for r in records])
        self.oq = np.array([outcome_quality(r["outcome"]) for r in records])

    def _qvec(self, q):
        toks = sym_tokens(q["symptoms"]) + lab_tokens(q["labs"]) + [f"age_{min(q['age'] // 10, 9)}"]
        if q["history"]: toks += [f"hist_{_t(h['dx'])}" for h in q["history"]]
        return normalize(self.svd.transform(self.vec.transform([" ".join(toks)])))[0]

    def search(self, query, k=8, weights=None, exclude_patient=None):
        q = normalise_query(query); w = dict(DEFAULT_W); w.update(weights or {})
        sem = (self.E @ self._qvec(q) + 1) / 2
        qb = np.zeros(len(self.vocab)); qtoks = set(sym_tokens(q["symptoms"]) + lab_tokens(q["labs"]))
        for t in qtoks:
            if t in self.vocab: qb[self.vocab[t]] = 1
        inter = self.B @ (qb * self.W); qsize = sum(token_weight(t) for t in qtoks)
        jac = inter / np.maximum(self.size + qsize - inter, 1e-9)
        demo = np.clip(1 - np.abs(self.ages - q["age"]) / 30, 0, 1) * .8 + (self.sexes == q["sex"]) * .2
        pre = w["semantic"] * sem + w["overlap"] * jac + w["demo"] * demo + w["outcome"] * self.oq
        cand = np.argsort(-pre)[: max(150, k * 20)]
        out = []
        for i in cand:
            r = self.records[i]
            if exclude_patient and r["patient_id"] == exclude_patient: continue
            ts = seq_sim(q["history"], r["history"]) if w["temporal"] else None
            comp = dict(semantic=float(sem[i]), overlap=float(jac[i]), temporal=ts, demo=float(demo[i]), outcome=float(self.oq[i]))
            active = {c: w[c] for c in comp if w[c] > 0 and comp[c] is not None}
            tot = sum(active.values()) or 1
            score = sum(w[c] * comp[c] for c in active) / tot
            fb = self.feedback.get(r["id"], 0); score *= 1 + .04 * max(-5, min(5, fb))
            out.append(dict(id=r["id"], score=float(score), components=comp, record=r))
        out.sort(key=lambda x: -x["score"])
        out = out[:k]
        qs = set(q["symptoms"]); ql = {l["name"] + ":" + l["flag"] for l in q["labs"] if l["flag"] != "normal"}
        for x in out:
            r = x["record"]; rs = set(r["symptoms"]); rl = {l["name"] + ":" + l["flag"] for l in r["labs"] if l["flag"] != "normal"}
            x["shared_symptoms"] = sorted(qs & rs); x["query_only_symptoms"] = sorted(qs - rs); x["case_only_symptoms"] = sorted(rs - qs)
            x["shared_abnormal_labs"] = sorted(ql & rl); x["case_only_abnormal_labs"] = sorted(rl - ql)
        return out

class KeywordBaseline:
    """BM25-style keyword search over symptom words only (no labs, no history, no structure)."""
    def __init__(self, records):
        self.records = records; self.v = TfidfVectorizer(sublinear_tf=True)
        self.X = self.v.fit_transform([" ".join(r["symptoms"]) for r in records])
    def search(self, query, k=8, **_):
        s = (self.X @ self.v.transform([" ".join(query.get("symptoms") or [])]).T).toarray().ravel()
        return [dict(id=self.records[i]["id"], score=float(s[i]), record=self.records[i]) for i in np.argsort(-s)[:k]]

class PlainRAGBaseline:
    """Document-style RAG: dense (LSA) retrieval over raw note text, no graph, no decision-record structure."""
    def __init__(self, records, n_components=64):
        self.records = records; self.v = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=2)
        X = self.v.fit_transform([r["note_text"] for r in records]); self.svd = TruncatedSVD(n_components, random_state=0)
        self.E = normalize(self.svd.fit_transform(X))
    def search(self, query, k=8, **_):
        q = normalise_query(query)
        text = f"{q['age']}{q['sex']} presented with " + ", ".join(q["symptoms"]) + ". Labs: " + ", ".join(f"{l['name']} {l['value']} ({l['flag']})" for l in q["labs"])
        s = self.E @ normalize(self.svd.transform(self.v.transform([text])))[0]
        return [dict(id=self.records[i]["id"], score=float(s[i]), record=self.records[i]) for i in np.argsort(-s)[:k]]
