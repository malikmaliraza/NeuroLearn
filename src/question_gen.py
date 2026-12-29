"""
Free AI question generator for the topic quiz.

Creates multiple-choice questions for one syllabus topic with a free, open-source model, through
OpenAI-compatible endpoints (the `openai` package). Providers are tried in order:

    1. Groq        GROQ_API_KEY         model config.GROQ_MODEL       (free tier, gpt-oss 120B; backups in
                                        config.GROQ_BACKUP_MODELS; each model has its own daily allowance)
    2. OpenRouter  OPENROUTER_API_KEY   model config.OPENROUTER_MODEL ("openrouter/free")
    3. Ollama      no key, local        model config.OLLAMA_MODEL     (offline fallback, if running)

Keys come from the environment or a .env file in the project folder. They are never printed,
logged or stored. Any error (rate limit, timeout, bad key, bad JSON) moves on to the next
provider; if none works, GenerationError carries a friendly message. The app never crashes.
"""
import json
import re
import urllib.request
from dataclasses import dataclass
from typing import Callable, List, Optional

from src import config

SETUP_HINT = ("To create questions automatically, add a free API key: get one at console.groq.com/keys "
              "(or openrouter.ai/keys), put it in a file named .env in the project folder as "
              "GROQ_API_KEY=your-key, then restart the app. You can also type questions in by hand.")

MODEL_NAMES = {"llama-3.3-70b-versatile": "Llama 3.3 70B", "openai/gpt-oss-120b": "gpt-oss 120B",
               "openai/gpt-oss-20b": "gpt-oss 20B", "openrouter/free": "a free open model",
               "qwen/qwen3.8-27b": "Qwen 3.8 27B",
               "llama3.2:3b": "Llama 3.2 3B"}


class GenerationError(Exception):
    """Raised with a message that is safe to show to the student."""


@dataclass
class Provider:
    name: str        # Groq / OpenRouter / Ollama
    base_url: str
    model: str
    api_key: str     # never shown

    @property
    def label(self):
        free = " (free)" if self.name != "Ollama" else " (on this computer)"
        return f"{MODEL_NAMES.get(self.model, self.model)} via {self.name}{free}"

    def __repr__(self):  # keep the key out of any log or traceback
        return f"Provider({self.name}, {self.model})"


def load_env():
    """Read a .env file in the project folder, if python-dotenv is installed (it does not override real env vars)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(config.ROOT / ".env", override=False)


def _ollama_has_model(base_url, model, timeout=0.5):
    """True if Ollama is running on this computer AND the configured model is downloaded."""
    root = base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    try:
        with urllib.request.urlopen(root + "/api/tags", timeout=timeout) as r:
            names = {m.get("name", "") for m in json.load(r).get("models", [])}
    except Exception:
        return False
    return model in names or f"{model}:latest" in names


def providers(check_ollama=True) -> List[Provider]:
    """The providers that can be tried now, in order of preference."""
    import os
    load_env()
    out = []
    if os.environ.get("GROQ_API_KEY", "").strip():
        for m in dict.fromkeys([config.GROQ_MODEL] + list(config.GROQ_BACKUP_MODELS)):
            out.append(Provider("Groq", config.GROQ_BASE_URL, m, os.environ["GROQ_API_KEY"].strip()))
    if os.environ.get("OPENROUTER_API_KEY", "").strip():
        out.append(Provider("OpenRouter", config.OPENROUTER_BASE_URL, config.OPENROUTER_MODEL,
                            os.environ["OPENROUTER_API_KEY"].strip()))
    if check_ollama and _ollama_has_model(config.OLLAMA_BASE_URL, config.OLLAMA_MODEL):
        out.append(Provider("Ollama", config.OLLAMA_BASE_URL, config.OLLAMA_MODEL, "ollama"))
    return out


def active_label():
    """e.g. 'Llama 3.3 70B via Groq (free)', or None when nothing is set up."""
    p = providers()
    return p[0].label if p else None


# ----------------------------------------------------------------- prompt + validation
# How to write questions for each Bloom level (a CLO's level). MCQs still, but the thinking asked changes.
BLOOM_RULES = {
    "C1": "Level C1 (remember): ask for definitions, facts and terms exactly as taught.",
    "C2": "Level C2 (understand): ask the student to explain, interpret, classify or compare ideas - not just recall "
          "a definition.",
    "C3": "Level C3 (apply): give a small concrete case, input or problem and ask what happens / what the result is "
          "when the method from the lecture is applied.",
    "C4": "Level C4 (analyse): give a short scenario, trace, output or set of conditions and ask the student to find "
          "the cause, the faulty step, or which conditions hold.",
    "C5": "Level C5 (evaluate): give a situation with several possible approaches and ask which one is best and why.",
    "C6": "Level C6 (create / design): give a short scenario with requirements and ask which design, architecture or "
          "combination of steps would best meet them.",
}


def bloom_rule(bloom):
    b = str(bloom or "").upper()
    if b in BLOOM_RULES:
        return BLOOM_RULES[b]
    if b[:1] in ("P", "A") and b[1:].isdigit():          # psychomotor / affective: treat as apply / understand
        return BLOOM_RULES["C3" if b[0] == "P" else "C2"]
    return None


def build_messages(subject_name, topic_name, other_topics=(), existing_questions=(), n=5, lecture_text=None,
                   bloom=None, clo_text=None):
    others = ", ".join(t for t in other_topics if t and t != topic_name) or "none listed"
    avoid = "\n".join(f"- {q}" for q in list(existing_questions)[-40:]) or "- (none yet)"
    rule = bloom_rule(bloom)
    level = ("- " + rule + (f" (course outcome: {clo_text})" if clo_text else "") + "\n- most questions at this level, "
             "one or two simpler ones are fine") if rule else \
        "- mix the difficulty: some recall, some understanding, some application / small calculations"
    material = (f"""
Lecture material for this topic, as taught in class (base every question on it; do not ask about things it does
not cover; use its terms and notation):
<<<
{lecture_text}
>>>
""" if lecture_text else "")
    system = ("You write accurate multiple-choice exam questions for university students. "
              "You reply with strict JSON only: no markdown, no code fences, no comments.")
    user = f"""Subject: {subject_name}
Topic: {topic_name}
Other topics in the same syllabus (do NOT ask about them unless needed for this topic): {others}

Write {n} multiple-choice questions about the topic "{topic_name}" in {subject_name}, at university level.
Rules:
- every question tests this topic only, and is factually correct
{level}
- exactly 4 options, all different and plausible, exactly ONE correct
- vary which option is correct
- the explanation is one sentence saying why the correct answer is right
- avoid trick questions, and avoid exact counts or details that depend on one particular tool's conventions
- before replying, check every question: the marked option must be correct and every other option wrong
- do not repeat or rephrase any of these existing questions:
{avoid}
{material}
Reply with a JSON array only, in this exact form:
[{{"question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0, "explanation": "..."}}]
answer_index is 0, 1, 2 or 3 (the position of the correct option)."""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_items(text):
    """Pull the list of question objects out of a model reply (tolerates code fences and a wrapping object)."""
    if not text:
        return []
    t = re.sub(r"```(?:json)?", "", str(text)).strip()
    # some models think aloud first (e.g. <think>...</think>)
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    candidates = [t]
    if "[" in t and "]" in t:
        candidates.append(t[t.index("["): t.rindex("]") + 1])
    if "{" in t and "}" in t:
        candidates.append(t[t.index("{"): t.rindex("}") + 1])
    for c in candidates:
        try:
            data = json.loads(c)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [data])
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
    return []


def _norm(s):
    return " ".join(str(s or "").lower().split())


def validate_item(item, seen=()):
    """A cleaned question dict, or None if the item is not usable (or repeats a question in `seen`)."""
    if not isinstance(item, dict):
        return None
    q = str(item.get("question") or "").strip()
    opts = item.get("options")
    expl = str(item.get("explanation") or "").strip()
    if not q or not expl or not isinstance(opts, list) or len(opts) != 4:
        return None
    opts = [str(o).strip() if o is not None else "" for o in opts]
    if any(not o for o in opts) or len({_norm(o) for o in opts}) != 4:
        return None
    try:
        ans = int(item.get("answer_index"))
    except (TypeError, ValueError):
        return None
    if isinstance(item.get("answer_index"), bool) or ans not in range(4):
        return None
    if _norm(q) in {_norm(s) for s in seen}:
        return None
    return {"question": q, "options": opts, "answer_index": ans, "explanation": expl}


def valid_items(items, existing=()):
    out, seen = [], list(existing)
    for it in items:
        v = validate_item(it, seen)
        if v:
            out.append(v)
            seen.append(v["question"])
    return out


# ----------------------------------------------------------------- calling the models
def _client(p: Provider):
    from openai import OpenAI
    return OpenAI(base_url=p.base_url, api_key=p.api_key, timeout=config.QUIZ_TIMEOUT_SECONDS, max_retries=0)


def _ask(client, p: Provider, messages):
    r = client.chat.completions.create(model=p.model, messages=messages, temperature=0.5, max_tokens=4000)
    return r.choices[0].message.content or ""


def friendly_error(err, p: Provider):
    """Turn any exception into a short message that never contains the key."""
    name = type(err).__name__
    status = getattr(err, "status_code", None)
    if name == "RateLimitError" or status == 429:
        why = "the free limit was reached for now (try again in a minute)"
    elif name in ("AuthenticationError", "PermissionDeniedError") or status in (401, 403):
        why = "the API key was not accepted - check it in your .env file"
    elif name == "APITimeoutError":
        why = f"no answer within {config.QUIZ_TIMEOUT_SECONDS} s"
    elif name == "APIConnectionError":
        why = "could not connect (check your internet connection)"
    elif name == "NotFoundError" or status == 404:
        why = f"the model '{p.model}' is not available - change it in src/config.py"
    elif name == "ImportError" or isinstance(err, ImportError):
        why = "the 'openai' package is missing - run: pip install -r requirements.txt"
    else:
        why = "the service returned an error"
    return f"{p.name}: {why}"


def generate(subject_name, topic_name, other_topics=(), existing_questions=(), n=None,
             provider_list: Optional[List[Provider]] = None, client_factory: Callable = _client,
             lecture_text=None, bloom=None, clo_text=None):
    """
    Create up to n new questions for one topic with ONE request per try.
    Retries once on the same provider if fewer than 3 valid questions came back, then moves on.
    Returns (questions, provider). Raises GenerationError with a friendly message if nothing worked.
    """
    n = n or config.QUESTIONS_PER_TOPIC
    plist = providers() if provider_list is None else provider_list
    if not plist:
        raise GenerationError(SETUP_HINT)
    problems, best = [], ([], None)
    for p in plist:
        got = []
        try:
            client = client_factory(p)
            for _ in range(2):  # first try + one retry
                need = n - len(got)
                msgs = build_messages(subject_name, topic_name, other_topics,
                                      list(existing_questions) + [g["question"] for g in got], need,
                                      lecture_text=lecture_text, bloom=bloom, clo_text=clo_text)
                got += valid_items(parse_items(_ask(client, p, msgs)),
                                   list(existing_questions) + [g["question"] for g in got])[:need]
                if len(got) >= min(3, n):
                    return got[:n], p
            problems.append(f"{p.name}: too few usable questions came back")
        except Exception as err:  # noqa: BLE001 - every failure means: try the next provider
            problems.append(friendly_error(err, p))
        if len(got) > len(best[0]):
            best = (got, p)
    if best[0]:
        return best[0][:n], best[1]
    raise GenerationError("Could not create questions right now. " + "; ".join(problems) + ".")


# ----------------------------------------------------------------- general requests (notes, topics, chat)
def _strip_thinking(text):
    """Some open models (Qwen) put their reasoning in <think> ... </think>; students only need the answer."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return re.sub(r"^.*?</think>", "", text, flags=re.S).strip()


def _retry_after(err):
    """Seconds the provider asks us to wait after a 429, if it says so."""
    try:
        v = err.response.headers.get("retry-after")
        return float(v) if v is not None else None
    except Exception:  # noqa: BLE001
        return None


def chat(messages, max_tokens=2000, temperature=0.3, provider_list: Optional[List[Provider]] = None,
         client_factory: Callable = _client, on_wait: Optional[Callable] = None, sleep: Callable = None):
    """
    One answer for a list of chat messages, from the first provider that works.
    If every provider hit its per-minute limit, waits once (up to config.AI_WAIT_SECONDS) and tries again.
    Returns (text, provider, tokens_used). Raises GenerationError with a friendly message otherwise.
    """
    import time
    sleep = sleep or time.sleep
    plist = providers() if provider_list is None else provider_list
    if not plist:
        raise GenerationError(SETUP_HINT.replace("To create questions automatically", "To use AI"))
    problems = []
    for round_ in range(2):
        waits, problems = [], []
        for p in plist:
            try:
                extra = {"reasoning_effort": "low"} if p.model.startswith("openai/gpt-oss") else {}
                r = client_factory(p).chat.completions.create(
                    model=p.model, messages=messages, temperature=temperature, max_tokens=max_tokens, **extra)
                text = _strip_thinking(r.choices[0].message.content or "")
                if text:
                    usage = getattr(r, "usage", None)
                    return text, p, int(getattr(usage, "total_tokens", 0) or 0)
                problems.append(f"{p.name}: empty answer")
            except Exception as err:  # noqa: BLE001 - try the next provider
                problems.append(friendly_error(err, p))
                if type(err).__name__ == "RateLimitError" or getattr(err, "status_code", None) == 429:
                    waits.append(_retry_after(err) or 20)
        if round_ == 0 and waits and len(waits) == len(plist) and min(waits) <= config.AI_WAIT_SECONDS:
            if on_wait:
                on_wait(int(min(waits)) + 1)
            sleep(min(waits) + 1)
            continue
        break
    raise GenerationError("AI is not available right now. " + "; ".join(dict.fromkeys(problems)) + ".")


def read_image(image_bytes, mime="image/png", client_factory: Callable = _client):
    """Transcribe a photo of slides or notes with a vision model, if the key has one. Returns text or raises."""
    import base64
    import os
    load_env()
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise GenerationError("Photos can only be read with AI (no AI key set up).")
    p = Provider("Groq", config.GROQ_BASE_URL, config.GROQ_VISION_MODEL, key)
    url = f"data:{mime};base64," + base64.b64encode(image_bytes).decode()
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "Transcribe all text in this image of lecture slides or notes. Keep headings and "
                                 "bullet points. Write formulas in plain text. Return only the text."},
        {"type": "image_url", "image_url": {"url": url}}]}]
    return chat(msgs, max_tokens=2000, temperature=0, provider_list=[p], client_factory=client_factory)
