"""Grounded answer generation: pluggable LLM providers, evidence-only prompting and a citation verifier."""
import json, os, re
from .knowledge import GUIDELINES
from .prompts import ANSWER_SYSTEM, ANSWER_USER

def _load_env():
    """Load key=value pairs from .env in the project root without overriding existing environment variables."""
    root_env = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    for path in dict.fromkeys([root_env, os.path.abspath(".env")]):
        if not os.path.isfile(path): continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s: continue
                k, v = s.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and v: os.environ.setdefault(k, v)

_load_env()

def _request_json(method, url, payload=None, headers=None, timeout=60):
    try:
        import httpx
        r = httpx.request(method, url, json=payload, headers=headers or {}, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except ModuleNotFoundError:
        import urllib.request
        hdrs = {"User-Agent": "cdm-client/1.0", **(headers or {})}
        data = None
        if payload is not None:
            hdrs["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

def _post_json(url, payload, headers=None, timeout=60):
    return _request_json("POST", url, payload=payload, headers=headers, timeout=timeout)

def _err_detail(e):
    code = getattr(getattr(e, "response", None), "status_code", None) or getattr(e, "code", None)
    body = ""
    resp = getattr(e, "response", None)
    if resp is not None:
        try:
            j = resp.json()
            err = j.get("error", j)
            body = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        except Exception:
            body = getattr(resp, "text", "") or ""
    head = f"{type(e).__name__} {code}" if code else type(e).__name__
    body = " ".join(str(body).split())[:140]
    return f"{head}: {body}" if body else head

class TemplateLLM:
    """Deterministic fallback that needs no model. It writes the answer directly from the retrieved records."""
    available = False
    name = "template"

class AnthropicLLM:
    name = "anthropic"
    def __init__(self, model=None):
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
        self.available = bool(os.getenv("ANTHROPIC_API_KEY"))
    def complete(self, system, user):
        import anthropic
        r = anthropic.Anthropic().messages.create(model=self.model, max_tokens=1200, system=system, messages=[dict(role="user", content=user)])
        return "".join(b.text for b in r.content if b.type == "text")

class GeminiLLM:
    name = "gemini"
    def __init__(self, model=None):
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.available = bool(self.api_key)
    def complete(self, system, user):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        data = _post_json(
            url,
            dict(systemInstruction=dict(parts=[dict(text=system)]),
                 contents=[dict(role="user", parts=[dict(text=user)])],
                 generationConfig=dict(maxOutputTokens=1200)),
            headers={"x-goog-api-key": self.api_key},
            timeout=60,
        )
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)

class GrokLLM:
    name = "grok"
    def __init__(self, model=None):
        self.api_key = os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY") or os.getenv("GROQ_API_KEY")
        self.is_groq = bool(os.getenv("GROQ_API_KEY") and not (os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY"))) or bool(self.api_key and self.api_key.startswith("gsk_"))
        if self.is_groq: self.name = "groq"
        self.base_url = "https://api.groq.com/openai/v1" if self.is_groq else "https://api.x.ai/v1"
        env_model = os.getenv("GROQ_MODEL") if self.is_groq else (os.getenv("XAI_MODEL") or os.getenv("GROK_MODEL"))
        self.model_explicit = bool(model or env_model)
        self.model = model or env_model or ("llama-3.3-70b-versatile" if self.is_groq else "grok-4.7")
        self.available = bool(self.api_key)
    def _chat(self, model, system, user):
        return _post_json(
            f"{self.base_url}/chat/completions",
            dict(model=model, messages=[dict(role="system", content=system), dict(role="user", content=user)]),
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=60,
        )["choices"][0]["message"]["content"]
    def _pick_model(self):
        data = _request_json("GET", f"{self.base_url}/models", headers={"Authorization": f"Bearer {self.api_key}"}, timeout=20)
        ids = [m["id"] for m in data.get("data", []) if m.get("id") and "image" not in m["id"] and "video" not in m["id"] and "whisper" not in m["id"]]
        prefs = ("llama-3.3", "llama", "qwen", "mixtral") if self.is_groq else ("grok-4", "grok-3", "grok-2", "grok")
        for pref in prefs:
            for mid in ids:
                if pref in mid: return mid
        return ids[0] if ids else self.model
    def complete(self, system, user):
        try:
            return self._chat(self.model, system, user)
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", None) or getattr(e, "code", None)
            if not self.model_explicit and code in (400, 404):
                try:
                    alt = self._pick_model()
                except Exception:
                    alt = None
                if alt and alt != self.model:
                    self.model = alt
                    return self._chat(alt, system, user)
            raise

class OllamaLLM:
    name = "ollama"
    def __init__(self, model=None, host=None):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1"); self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.available = bool(os.getenv("OLLAMA_MODEL"))
    def complete(self, system, user):
        data = _post_json(f"{self.host}/api/chat", dict(model=self.model, stream=False, messages=[dict(role="system", content=system), dict(role="user", content=user)]), timeout=120)
        return data["message"]["content"]

def get_llm():
    _load_env()
    providers = (AnthropicLLM, GeminiLLM, GrokLLM, OllamaLLM)
    pref = (os.getenv("CDM_LLM_PROVIDER") or "").strip().lower()
    if pref == "template": return TemplateLLM()
    if pref:
        for cls in providers:
            m = cls()
            if (cls.name == pref or m.name == pref) and m.available: return m
    for cls in providers:
        m = cls()
        if m.available: return m
    return TemplateLLM()

def guideline_passages(results, k=8):
    ids = []
    for x in results[:k]:
        g = x["record"]["guideline"]
        if g and g not in ids: ids.append(g)
    return {g: GUIDELINES[g] for g in ids if g in GUIDELINES}

def build_prompt(query, results, question, k=8):
    recs = "\n".join(f"[{x['id']}] diagnosis: {x['record']['chosen_diagnosis']} | symptoms: {', '.join(x['record']['symptoms'])} | reasoning: {x['record']['rationale']} | "
                     f"rejected: {'; '.join(a['diagnosis'] + ' (' + a['reason'] + ')' for a in x['record']['rejected_alternatives']) or 'none documented'} | "
                     f"guideline: {x['record']['guideline']} | outcome: {x['record']['outcome']['status']}" for x in results[:k])
    gl = "\n".join(f"{g}: {t[0]}. {t[1]}" for g, t in guideline_passages(results, k).items())
    return ANSWER_USER.format(patient=json.dumps({a: b for a, b in query.items() if a != "history"}) + " history=" + json.dumps(query.get("history")), records=recs, guidelines=gl or "none", question=question)

def template_answer(exp, results):
    lines = []; by = {}
    for x in results[:8]: by.setdefault(x["record"]["chosen_diagnosis"], []).append(x)
    for dx, p in list(exp["diagnosis_support"].items())[:3]:
        xs = by[dx]; best = xs[0]; r = best["record"]
        ids = ", ".join(f"[{x['id']}]" for x in xs[:3])
        rej = "; ".join(f"{a['diagnosis']} was ruled out because {a['reason']}" for a in r["rejected_alternatives"]) or "no alternatives were documented"
        g = GUIDELINES.get(r["guideline"], (r["guideline"] or "no guideline cited",))[0]
        lines.append(f"{dx} has {round(p * 100)}% support from {len(xs)} similar case(s) {ids}. In [{best['id']}] the recorded reasoning was: {r['rationale']}. There, {rej}. Guideline cited: {g}.")
    for w in exp["why_not"][:2]:
        t = f" A discriminating test would be {', '.join(w['suggested_tests'])}." if w["suggested_tests"] else ""
        u = f" Findings its cases do not explain: {', '.join(w['unexplained_symptoms'])}." if w["unexplained_symptoms"] else ""
        lines.append(f"Why not {w['diagnosis']}?{u}{t}")
    lines.append("This is decision support from historical cases, not a diagnosis. Clinician review is required.")
    return "\n".join(lines)

def verify(answer, results):
    """Keep only sentences whose cited record IDs were really retrieved. Returns (clean answer, report)."""
    valid = {x["id"] for x in results}; kept, dropped, cited = [], [], set()
    for sent in re.split(r"(?<=[.!?])\s+|\n+", answer):
        ids = set(re.findall(r"DR-\d+", sent))
        if ids - valid: dropped.append(sent)
        else: kept.append(sent); cited |= ids
    return "\n".join(kept), dict(cited=sorted(cited), dropped_sentences=len(dropped), all_citations_valid=not dropped)

def answer(query, results, exp, question="What are the likely diagnoses and why?", llm=None):
    llm = llm or get_llm()
    if getattr(llm, "available", False):
        try:
            raw = llm.complete(ANSWER_SYSTEM, build_prompt(query, results, question)); src = llm.name
        except Exception as e:
            err = _err_detail(e)
            print(f"[CDM LLM error] {err}")
            raw, src = template_answer(exp, results), f"template (llm error: {err})"
    else: raw, src = template_answer(exp, results), "template"
    text, rep = verify(raw, results)
    return dict(text=text, source=src, verification=rep, guidelines={g: dict(title=t[0], text=t[1]) for g, t in guideline_passages(results).items()})
