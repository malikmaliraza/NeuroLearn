"""
Course learning outcomes (CLOs): reading pasted CLO text and linking CLOs to syllabus topics.

Pasted text is read with tolerant rules, so all of these work:
    CLO1: Design neural network architectures and deep learning models (Bloom: C6, GA4) 30%
    CLO-2  Apply neural networks to solve classification problems   C3   GA5   SDG 4   35%
    | CLO3 | Analyze deep learning results | C4 | GA3 | 35% |          (a table copied from Word)
If a CLO has no Bloom level, it is estimated from its first verb (Design -> C6, Apply -> C3, ...).

Links to topics: with AI the model gets the CLO texts and the topic names and returns JSON; without AI each topic
goes to the CLO that shares the most words with it. The student checks and edits the links either way.
"""
import difflib
import re

from src import question_gen as qg
from src.lectures import _words

BLOOM_LEVELS = [f"C{i}" for i in range(1, 7)] + [f"P{i}" for i in range(1, 8)] + [f"A{i}" for i in range(1, 6)]
BLOOM_NAMES = {"C1": "Remember", "C2": "Understand", "C3": "Apply", "C4": "Analyse", "C5": "Evaluate", "C6": "Create",
               "P1": "Perception", "P2": "Set", "P3": "Guided response", "P4": "Mechanism", "P5": "Complex response",
               "P6": "Adaptation", "P7": "Origination", "A1": "Receive", "A2": "Respond", "A3": "Value",
               "A4": "Organise", "A5": "Characterise"}
VERB_LEVEL = {
    "C1": "define list name recall recognise recognize identify state memorize memorise label match outline",
    "C2": "understand explain describe discuss summarize summarise classify interpret illustrate compare "
          "demonstrate comprehend express",
    "C3": "apply use solve implement compute calculate execute employ operate practice practise program code "
          "perform construct",
    "C4": "analyze analyse examine differentiate distinguish investigate test debug break categorize categorise "
          "contrast inspect",
    "C5": "evaluate assess justify critique judge select choose recommend appraise defend validate verify",
    "C6": "design create develop formulate build compose plan propose produce devise invent model synthesize "
          "synthesise generate integrate",
}
VERB_TO_LEVEL = {v: lvl for lvl, words in VERB_LEVEL.items() for v in words.split()}

CODE_RE = re.compile(r"^\s*(?:[-•*|]\s*)?CLO[\s\-_#.]*(\d{1,2})\b\s*[:.\-–)|]*\s*", re.I)
BLOOM_RE = re.compile(r"\b(C[1-6]|P[1-7]|A[1-5])\b")
BLOOM_WORD_RE = re.compile(r"bloom'?s?\s*(?:level|taxonomy)?\s*[:\-=]?\s*([A-Za-z]+)", re.I)
GA_RE = re.compile(r"\b(GA|PLO)\s*[-:#]?\s*(\d{1,2})\b", re.I)
SDG_RE = re.compile(r"\bSDGs?\s*[-:#]?\s*(\d{1,2}(?:\s*[,&/]\s*\d{1,2})*)", re.I)
WEIGHT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
HEADER_WORDS = {"description", "bloom", "weight", "weightage", "taxonomy", "domain", "plo", "ga", "sdg", "clo",
                "statement", "level", "no", "sr", "#", "outcome", "outcomes", "course", "learning"}


def _is_header(line):
    words = set(re.findall(r"[a-z#]+", line.lower()))
    return bool(words) and len(words - HEADER_WORDS) <= 1 and len(words & HEADER_WORDS) >= 2


def infer_bloom(description):
    """Bloom level from the first action verb, e.g. 'Design ...' -> C6. None if no known verb."""
    for w in re.findall(r"[a-z]+", description.lower())[:6]:
        for cand in (w, w[:-1] if w.endswith("s") else w, w[:-2] if w.endswith("ed") else w):
            if cand in VERB_TO_LEVEL:
                return VERB_TO_LEVEL[cand]
    return None


def _parse_one(code, text):
    raw = text
    bloom = BLOOM_RE.search(raw)
    bloom = bloom.group(1).upper() if bloom else None
    if not bloom:
        m = BLOOM_WORD_RE.search(raw)
        if m and m.group(1).lower() in VERB_TO_LEVEL:
            bloom = VERB_TO_LEVEL[m.group(1).lower()]
    ga = ", ".join(dict.fromkeys(f"{k.upper()}{n}" for k, n in GA_RE.findall(raw))) or None
    sdg = SDG_RE.search(raw)
    sdg = "SDG " + re.sub(r"\s+", "", sdg.group(1)).replace(",", ", ") if sdg else None
    weights = WEIGHT_RE.findall(raw)
    weight = float(weights[-1]) if weights else None
    # description = what is left once the tags are removed
    d = re.sub(r"\(([^()]*)\)", lambda m: "" if re.search(r"bloom|\bGA|\bPLO|\bSDG|\b[CPA][1-7]\b|%", m.group(1), re.I)
               else m.group(0), raw)
    d = BLOOM_WORD_RE.sub("", d)
    for rx in (GA_RE, SDG_RE, WEIGHT_RE):
        d = rx.sub("", d)
    d = re.sub(r"(?<![A-Za-z])(C[1-6]|P[1-7]|A[1-5])(?![A-Za-z0-9])", "", d)
    d = re.sub(r"\b(weight(age)?|marks?)\s*[:=]?\s*$", "", d.strip(), flags=re.I)
    d = re.sub(r"[|\t]+", " ", d)
    d = re.sub(r"\s*[,;:]\s*(?=[,;:]|$)", "", d)
    d = re.sub(r"\s{2,}", " ", d).strip(" ,;:-–|.")
    inferred = False
    if not bloom and d:
        bloom, inferred = infer_bloom(d), True
    return {"code": code, "description": d, "bloom": bloom, "bloom_inferred": inferred and bool(bloom),
            "ga": ga, "sdg": sdg, "weight_pct": weight}


def parse_clos(text):
    """List of CLO dicts from pasted text (see the module docstring for accepted formats)."""
    text = re.sub(r"(?<!^)(?<!\n)\s*(?=\bCLO[\s\-_#.]*\d{1,2}\b)", "\n", str(text or ""), flags=re.I)
    lines = [l.strip() for l in text.splitlines() if l.strip() and not _is_header(l)]
    if not lines:
        return []
    items = []
    has_codes = any(CODE_RE.match(l) for l in lines)
    for line in lines:
        m = CODE_RE.match(line)
        if m:
            items.append([f"CLO{int(m.group(1))}", line[m.end():]])
        elif has_codes and items:
            items[-1][1] += " " + line          # wrapped onto the next line
        elif not has_codes:
            items.append([f"CLO{len(items) + 1}", re.sub(r"^\s*(\d{1,2}[.)]|[-•*])\s*", "", line)])
    out = [_parse_one(code, t) for code, t in items]
    return [o for o in out if len(o["description"]) >= 5]


def check_weights(clos):
    """(total %, message or None). Warns when weights are missing or do not add up to 100%."""
    w = [c.get("weight_pct") for c in clos]
    vals = [float(x) for x in w if x is not None and x == x]
    total = sum(vals)
    if not clos:
        return 0.0, None
    if not vals:
        return 0.0, "No weights found: all CLOs count equally until you add them."
    if len(vals) < len(clos):
        return total, f"{len(clos) - len(vals)} CLO(s) have no weight. Weights should add up to 100%."
    if abs(total - 100) > 0.5:
        return total, f"Weights add up to {total:g}%, not 100%. Check them."
    return total, None


# ------------------------------------------------------------------ links to topics
def mapping_messages(subject, clos, topic_names):
    lines = "\n".join(f"{c['code']}: {c['description']}" + (f" (Bloom {c['bloom']})" if c.get("bloom") else "")
                      for c in clos)
    names = "\n".join(f"- {t}" for t in topic_names)
    return [
        {"role": "system", "content": "You map university course learning outcomes (CLOs) to syllabus topics. "
                                      "Reply with JSON only."},
        {"role": "user", "content":
            f"Subject: {subject}\n\nCLOs:\n{lines}\n\nSyllabus topics:\n{names}\n\n"
            "For each CLO list the topics a student must master to achieve it. Use the topic names exactly as "
            "written above. A topic may support several CLOs; every topic should support at least one CLO if it "
            "fits any.\n"
            'Reply as JSON: {"links": [{"clo": "CLO1", "topics": ["exact topic name", "..."]}]}'}]


def _match_topic(name, by_norm):
    key = " ".join(str(name).lower().split())
    if key in by_norm:
        return by_norm[key]
    close = difflib.get_close_matches(key, list(by_norm), n=1, cutoff=0.88)
    return by_norm[close[0]] if close else None


def parse_mapping(reply, clo_codes, topics):
    """{clo code: [topic ids]} from the model's JSON. Unknown CLOs / topic names are ignored."""
    by_norm = {" ".join(str(n).lower().split()): int(i) for i, n in zip(topics["id"], topics["name"])}
    codes = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in clo_codes}
    out = {c: [] for c in clo_codes}
    for item in qg.parse_items(reply):
        code = codes.get(re.sub(r"[^a-z0-9]", "", str(item.get("clo", "")).lower()))
        if not code:
            continue
        for name in item.get("topics") or []:
            tid = _match_topic(name, by_norm)
            if tid is not None and tid not in out[code]:
                out[code].append(tid)
    return out


def offline_mapping(clos, topics):
    """Each topic goes to the CLO whose text shares the most words with the topic name (no AI)."""
    out = {c["code"]: [] for c in clos}
    clo_words = {c["code"]: set(_words(c["description"])) for c in clos}
    for tid, name in zip(topics["id"], topics["name"]):
        tw = set(_words(name))
        best = max(clos, key=lambda c: len(tw & clo_words[c["code"]]), default=None)
        if best is not None and tw & clo_words[best["code"]]:
            out[best["code"]].append(int(tid))
    return out


def suggest_mapping(subject, clos, topics, use_ai=True, **ai_kwargs):
    """Returns dict(links {code: [topic ids]}, source, provider, tokens, message)."""
    offline = offline_mapping(clos, topics)
    if not use_ai or not len(topics) or not clos:
        return {"links": offline, "source": "offline", "provider": None, "tokens": 0, "message": None}
    try:
        reply, p, tokens = qg.chat(mapping_messages(subject, clos, list(topics["name"])), max_tokens=1500,
                                   temperature=0.1, **ai_kwargs)
        links = parse_mapping(reply, [c["code"] for c in clos], topics)
        if any(links.values()):
            return {"links": links, "source": "ai", "provider": p, "tokens": tokens, "message": None}
        msg = "the AI answer could not be read"
    except qg.GenerationError as err:
        msg = str(err)
    return {"links": offline, "source": "offline", "provider": None, "tokens": 0, "message": msg}
