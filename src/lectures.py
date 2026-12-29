"""
Lectures: text extraction, topics, study notes and the study assistant (chatbot).

Everything works without AI:
  * text comes out of PDF / PPTX / DOCX files locally (pypdf, python-pptx, python-docx);
  * topics come from slide titles and headings;
  * notes are built from the lecture's own text (headings, definitions, formulas, key points);
  * the assistant shows the matching parts of your lectures.
With a free AI provider (src/question_gen.py) the same features give better results. Requests are kept small
so they fit the free limits (Groq: about 8,000 tokens a minute and 100 requests a day per model), and every
result is saved, so nothing is generated twice.

Lecture text is stored inside the lecture as simple Markdown: "## " lines are slide titles / headings,
"- " lines are bullet points. All the features below read that format.
"""
import html
import io
import math
import re
import shutil
from collections import Counter
from pathlib import Path

from src import config
from src import question_gen as qg

BULLETS = "•▪◦●○■□➢➤►▶✓✔❖◆◇–—*·o-"
GENERIC_HEADINGS = {
    "outline", "agenda", "contents", "table of contents", "overview", "introduction", "intro", "summary",
    "conclusion", "conclusions", "references", "reference", "bibliography", "questions", "any questions",
    "q&a", "q & a", "thank you", "thanks", "the end", "objectives", "learning objectives", "learning outcomes",
    "today's lecture", "todays lecture", "today", "recap", "review", "example", "examples", "exercise",
    "exercises", "activity", "quiz", "assignment", "announcements", "reading", "readings", "acknowledgement",
    "acknowledgements", "untitled", "lecture", "discussion", "class activity", "practice", "solution",
}
STOP = set("""a an the and or of to in on for with by from as at is are was were be been being this that these those
it its into than then there their they them we you your our can could will would should may might must do does did
not no yes if else when which what who whom how why where also such using use used per via about over under between
each any all some more most other only same so very just like lecture slide page chapter""".split())

STYLES = {
    "Short & simple": "Very short notes: for every topic 3-5 bullet points with only the essential idea, in plain words. "
                      "No long explanations. A student should be able to read everything in 5 minutes.",
    "Exam revision": "Revision sheet for the exam: for every topic the key terms with one-line definitions, important "
                     "formulas or steps, and common mistakes. End with a section '## Likely exam questions' with 5-8 "
                     "questions (short and long) based on this lecture.",
    "Detailed": "Detailed notes: explain every concept step by step, as a good teacher would, with a small example "
                "for each important idea, and the 'why' behind it. Keep every topic of the lecture.",
    "Concept-first": "For a student meeting this for the first time: for every topic start with a simple everyday "
                     "analogy or intuition (1-2 lines, marked 'Idea:'), then the proper definition, then the key "
                     "points. Make the concept click before the details.",
}
STYLE_TOKENS = {"Short & simple": 1500, "Exam revision": 2500, "Detailed": 3500, "Concept-first": 3000}
LANGUAGES = ["English", "Roman Urdu"]
LANGUAGE_RULE = {
    "English": "Write in simple, clear English.",
    "Roman Urdu": "Write in Roman Urdu (Urdu written in English letters, the way Pakistani students write, e.g. "
                  "'Ye concept is liye zaroori hai kyun ke ...'). Keep technical terms, definitions' key words, "
                  "formulas and code in English, because exams use them. Headings may stay in English.",
}


# ============================================================ files
def safe_name(name):
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "", Path(name).name).strip().replace(" ", "_")
    return stem[:120] or "lecture"


def subject_dir(user_id, subject_id):
    return config.uploads_dir() / str(int(user_id)) / str(int(subject_id))


def save_upload(user_id, subject_id, filename, data, stamp):
    """Keep the original file on this computer. Returns its path."""
    d = subject_dir(user_id, subject_id)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{stamp}_{safe_name(filename)}"
    path.write_bytes(data)
    return path


def _inside_uploads(path):
    try:
        Path(path).resolve().relative_to(config.uploads_dir().resolve())
        return True
    except (ValueError, OSError):
        return False


def remove_file(path):
    """Delete a stored lecture file (only ever inside the uploads folder)."""
    if path and _inside_uploads(path) and Path(path).is_file():
        Path(path).unlink()


def remove_subject_files(user_id, subject_id):
    d = subject_dir(user_id, subject_id)
    if d.is_dir() and _inside_uploads(d):
        shutil.rmtree(d)


# ============================================================ text extraction
def _clean_line(s):
    s = re.sub(r"[\x00-\x08\x0b-\x1f\x7f​﻿]", "", str(s or "")).replace("\t", " ")
    return re.sub(r" {2,}", " ", s).strip()


def _bullet(s):
    """'• point' / '- point' -> ('point', True)."""
    s = _clean_line(s)
    m = re.match(rf"^[{re.escape(BULLETS)}]\s+(.*)$", s) or re.match(r"^(?:\d{1,2}[.)]|[a-z][.)])\s+(.*)$", s)
    return (m.group(1).strip(), True) if m else (s, False)


def _pptx(data):
    from pptx import Presentation
    prs = Presentation(io.BytesIO(data))
    out, first_title = [], None
    for i, slide in enumerate(prs.slides, 1):
        title, lines = None, []
        title_shape = slide.shapes.title
        if title_shape is not None and title_shape.has_text_frame:
            title = _clean_line(title_shape.text_frame.text.replace("\n", " ").replace("\x0b", " "))
        for shape in slide.shapes:
            if title_shape is not None and shape.shape_id == title_shape.shape_id:
                continue
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    t = _clean_line(para.text)
                    if t:
                        lines.append("  " * min(para.level, 3) + "- " + _bullet(t)[0])
            elif getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [_clean_line(c.text) for c in row.cells]
                    if any(cells):
                        lines.append("- " + " | ".join(cells))
        if slide.has_notes_slide:
            note = _clean_line(slide.notes_slide.notes_text_frame.text.replace("\n", " "))
            if note:
                lines.append(f"- Notes: {note}")
        if not title and lines:
            title = lines.pop(0).strip()[2:]
        if title or lines:
            first_title = first_title or title
            out.append(f"## {title or f'Slide {i}'}")
            out += lines
    return "\n".join(out), first_title


def _docx(data):
    import docx
    d = docx.Document(io.BytesIO(data))
    out, first = [], None
    for p in d.paragraphs:
        t = _clean_line(p.text)
        if not t:
            continue
        style = (p.style.name or "").lower() if p.style is not None else ""
        if style.startswith("title") or style.startswith("heading"):
            level = re.findall(r"\d", style)
            out.append(("### " if level and int(level[0]) >= 2 else "## ") + t)
            first = first or t
        elif "list" in style:
            out.append("- " + _bullet(t)[0])
        else:
            text, is_b = _bullet(t)
            out.append(("- " if is_b else "") + text)
    for table in d.tables:
        for row in table.rows:
            cells = [_clean_line(c.text) for c in row.cells]
            if any(cells):
                out.append("- " + " | ".join(dict.fromkeys(cells)))
    title = first or _clean_line(d.core_properties.title or "") or None
    return "\n".join(out), title


def _looks_like_heading(line, nxt=""):
    words = line.split()
    if not (1 <= len(words) <= 10) or len(line) > 80 or line[-1:] in ".,;:" or re.search(r"[=<>]", line):
        return False
    if sum(c.isalpha() for c in line) < 3:
        return False
    title_case = sum(w[:1].isupper() for w in words if w[:1].isalpha()) >= max(1, len(words) * 0.6)
    return line.isupper() or title_case


def _pdf(data):
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - a broken page should not stop the rest
            txt = ""
        pages.append([_clean_line(x) for x in txt.splitlines() if _clean_line(x)])
    # lines printed on most pages (university name, course code, page footers) are noise
    counts = Counter(l for p in pages for l in set(p))
    noise = {l for l, c in counts.items() if len(pages) >= 4 and c >= 0.5 * len(pages)}
    out, first = [], None
    for p in pages:
        lines = [l for l in p if l not in noise and not re.fullmatch(r"\d{1,3}(\s*/\s*\d{1,3})?", l)]
        for j, line in enumerate(lines):
            text, is_b = _bullet(line)
            if not is_b and (j == 0 and _looks_like_heading(text) or j > 0 and _looks_like_heading(text) and len(text) < 50
                             and (j + 1 < len(lines) and len(lines[j + 1]) > len(text))):
                out.append("## " + text)
                first = first or text
            else:
                out.append(("- " if is_b else "") + text)
    meta = ""
    try:
        meta = _clean_line((reader.metadata or {}).get("/Title", "") or "")
    except Exception:  # noqa: BLE001
        pass
    meta = re.sub(r"^(microsoft (power ?point|word)\s*-\s*)", "", meta, flags=re.I)
    meta = re.sub(r"\.(pptx?|docx?)$", "", meta, flags=re.I)
    return "\n".join(out), (meta if len(meta) > 3 else None) or first


def file_kind(filename):
    ext = Path(filename).suffix.lower().lstrip(".")
    return "jpg" if ext == "jpeg" else ext


def extract(data, filename):
    """Text of one lecture file. Returns dict(kind, text, title, error). Photos give empty text here."""
    kind = file_kind(filename)
    try:
        if kind == "pptx":
            text, title = _pptx(data)
        elif kind == "docx":
            text, title = _docx(data)
        elif kind == "pdf":
            text, title = _pdf(data)
        elif kind in ("png", "jpg"):
            return {"kind": kind, "text": "", "title": None, "error": None}
        else:
            return {"kind": kind, "text": "", "title": None, "error": f"'.{kind}' files are not supported"}
    except Exception as err:  # noqa: BLE001 - a damaged file must not crash the app
        return {"kind": kind, "text": "", "title": None, "error": f"could not read the file ({type(err).__name__})"}
    err = None if text.strip() else ("no text found - it may be a scanned PDF (images only)" if kind == "pdf"
                                    else "no text found in the file")
    return {"kind": kind, "text": text.strip(), "title": title, "error": err}


def guess_number(filename):
    """'Lecture 03 - Deadlocks.pdf' -> 3 (None if the name has no number)."""
    stem = Path(filename).stem
    m = re.search(r"(?:lec(?:ture)?|week|wk|class|session|l)[\s_\-.#]*0*(\d{1,2})(?!\d)", stem, flags=re.I) \
        or re.match(r"^0*(\d{1,2})(?!\d)", stem)
    return int(m.group(1)) if m else None


def guess_title(filename, extracted_title=None):
    t = _clean_line(extracted_title or "")
    t = re.sub(r"^(lecture|lec|week|chapter|unit|class)\s*#?\s*\d+\s*[:.\-–]\s*", "", t, flags=re.I).strip()
    if 3 <= len(t) <= 90 and t.lower() not in GENERIC_HEADINGS:
        return t
    stem = re.sub(r"[_\-]+", " ", Path(filename).stem)
    return _clean_line(re.sub(r"\s{2,}", " ", stem)).strip() or "Lecture"


# ============================================================ reading the stored text
def sections(text):
    """[(heading or None, [lines])] from the stored lecture text."""
    out, head, lines = [], None, []
    for raw in (text or "").splitlines():
        line = raw.rstrip()
        if re.match(r"^#{1,3} ", line):
            if head is not None or lines:
                out.append((head, lines))
            head, lines = re.sub(r"^#{1,3} ", "", line).strip(), []
        elif line.strip():
            lines.append(line.strip())
    if head is not None or lines:
        out.append((head, lines))
    return out


def plain(line):
    return re.sub(r"^-\s+", "", line.strip()).strip()


def clean_heading(h):
    h = re.sub(r"^(slide|page)\s*\d+\s*[:.\-]?\s*", "", h or "", flags=re.I)
    h = re.sub(r"^(lecture|lec|week|chapter|unit)\s*#?\s*\d+\s*[:.\-–]?\s*", "", h, flags=re.I)
    h = re.sub(r"\s*\(?\b(cont(?:inued|'?d|d)?\.?)\)?\s*$", "", h, flags=re.I)
    h = re.sub(r"^\d+(\.\d+)*[.)]?\s+", "", h)
    h = re.sub(r"^(what|who)\s+(is|are)\s+(an?\s+|the\s+)?", "", h.strip(), flags=re.I).rstrip("?")   # "What is a Deadlock?"
    h = h.strip(" -–:|.")
    return h[:1].upper() + h[1:]


def offline_topics(text, lecture_title="", limit=12):
    """Topic names from slide titles / headings, without AI."""
    seen, out = set(), []
    for head, _ in sections(text):
        h = clean_heading(head or "")
        key = " ".join(h.lower().split())
        if (not h or key in GENERIC_HEADINGS or key == (lecture_title or "").strip().lower() or len(h) > 70
                or len(h) < 3 or re.fullmatch(r"(slide|page)\s*\d+", key) or key in seen):
            continue
        seen.add(key)
        out.append({"topic": h, "description": ""})
    return out[:limit]


def condense(text, limit):
    """Headings + their first lines, until the limit: enough to recognise the topics of a long lecture."""
    secs = sections(text)
    if len(text) <= limit:
        return text
    per = max(1, (limit // max(1, len(secs))) // 90)
    out = []
    for head, lines in secs:
        out.append(f"## {head}" if head else "")
        out += lines[:per]
    return "\n".join(out)[:limit]


def chunks(text, size=None):
    """Split the lecture into parts that fit one free-tier request, keeping each heading with its points."""
    size = size or config.AI_CHUNK_CHARS
    parts, cur = [], ""
    for head, lines in sections(text):
        block = "\n".join(([f"## {head}"] if head else []) + lines)
        while len(block) > size:                       # one giant section: split it on line breaks
            cut = block.rfind("\n", 0, size)
            cut = cut if cut > size // 2 else size
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(block[:cut])
            block = block[cut:].lstrip("\n")
        if len(cur) + len(block) + 1 > size and cur:
            parts.append(cur)
            cur = ""
        cur = f"{cur}\n{block}" if cur else block
    if cur.strip():
        parts.append(cur)
    return parts


# ============================================================ topics with AI
def topic_messages(subject, lecture_title, text, existing_topics):
    known = ", ".join(existing_topics[:60]) or "none yet"
    return [
        {"role": "system", "content": "You find the exam-relevant topics of a university lecture. Reply with JSON only."},
        {"role": "user", "content":
            f"Subject: {subject}\nLecture: {lecture_title}\nTopics already in the syllabus: {known}\n\n"
            f"Lecture text:\n<<<\n{text}\n>>>\n\n"
            "List the 5-12 main topics a student must study from THIS lecture (not generic ones like Introduction, "
            "Outline, Summary, References). Topic names: 2-6 words, specific, no numbering. If a topic is the same "
            "as one already in the syllabus, use exactly that existing name. No duplicates.\n"
            'Reply as JSON: {"topics": [{"topic": "...", "description": "one short line"}]}'}]


def parse_topics(reply):
    out, seen = [], set()
    for item in qg.parse_items(reply):
        name = clean_heading(_clean_line(item.get("topic") or item.get("name") or ""))
        key = name.lower()
        if 2 < len(name) <= 80 and key not in seen and key not in GENERIC_HEADINGS:
            seen.add(key)
            out.append({"topic": name, "description": _clean_line(item.get("description") or "")[:160]})
    return out[:12]


def suggest_topics(subject, lecture_title, text, existing_topics, use_ai=True, **ai_kwargs):
    """Returns dict(topics, source, provider, tokens, message). Falls back to headings if AI is not usable."""
    offline = offline_topics(text, lecture_title)
    if not use_ai or not text.strip():
        return {"topics": offline, "source": "offline", "provider": None, "tokens": 0, "message": None}
    try:
        reply, p, tokens = qg.chat(topic_messages(subject, lecture_title, condense(text, config.AI_TOPICS_CHARS),
                                                  list(existing_topics)), max_tokens=1200, temperature=0.2, **ai_kwargs)
        got = parse_topics(reply)
        if got:
            return {"topics": got, "source": "ai", "provider": p, "tokens": tokens, "message": None}
        msg = "the AI answer could not be read"
    except qg.GenerationError as err:
        msg = str(err)
    return {"topics": offline, "source": "offline", "provider": None, "tokens": 0, "message": msg}


def match_existing(name, existing_names):
    """The syllabus topic with the same name (case and spaces ignored), or None."""
    key = " ".join(name.lower().split())
    return next((e for e in existing_names if " ".join(str(e).lower().split()) == key), None)


# ============================================================ notes
def note_messages(subject, lecture_title, text, style, language, part=1, n_parts=1):
    part_rule = ("" if n_parts == 1 else
                 f"This is part {part} of {n_parts} of the lecture: write notes for this part only, with no "
                 "introduction or conclusion for the whole lecture." +
                 ("" if part == n_parts else " Do not add an exam-questions section in this part."))
    return [
        {"role": "system", "content":
            "You are a patient university tutor who writes study notes from lecture material. Use ONLY the lecture "
            "text you are given: do not add topics that are not in it (a short example to explain an idea is fine). "
            "If the text has an error, follow the standard correct fact. Output Markdown only: '## ' for each topic, "
            "'- ' bullet points, **bold** for key terms, formulas in plain text. No preamble, no closing remarks."},
        {"role": "user", "content":
            f"Subject: {subject}\nLecture: {lecture_title}\nStyle: {STYLES[style]}\nLanguage: {LANGUAGE_RULE[language]}\n"
            f"{part_rule}\n\nLecture text:\n<<<\n{text}\n>>>"}]


DEF_RE = re.compile(r"^\**(?P<term>[A-Za-z][\w\s\-/()']{1,50}?)\**\s*(?P<sep>:|–|—| - | is defined as | refers to | means "
                    r"| is called | are called | is an? | is the | are )\s*(?P<rest>.{6,})$")
FORMULA_RE = re.compile(r"(?:[A-Za-z0-9)\]]\s*=\s*\S)|[∑∫√≤≥≠∂∆πθλμσ→⇒]|\b(?:log|exp|sin|cos|max|min)\s*\(")

OFFLINE_LABELS = {
    "English": {"note": "> Made without AI: these notes are taken directly from your lecture's text. "
                        "With AI available they will be clearer and fuller.",
                "defs": "Key definitions", "formulas": "Formulas and rules", "topics": "Topic by topic",
                "questions": "Likely exam questions", "idea": "Idea", "details": "Details",
                "q": ["Define {a} and explain it with an example.", "Explain {a}. Why is it important?",
                      "Write short notes on {a}.", "Explain {a} step by step with a diagram or example."]},
    "Roman Urdu": {"note": "> Ye notes AI ke baghair banaye gaye hain: aap ke lecture ke text se seedhe liye gaye hain, "
                           "is liye zyada tar English mein hain. AI available ho to ye zyada aasaan aur mukammal honge.",
                   "defs": "Ahem definitions", "formulas": "Formulas aur rules", "topics": "Har topic ka khulasa",
                   "questions": "Exam mein aa sakne wale sawal", "idea": "Asal baat", "details": "Tafseel",
                   "q": ["{a} ki definition likhein aur misaal se samjhayein.", "{a} ko explain karein. Ye kyun zaroori hai?",
                         "{a} par short note likhein.", "{a} ko step by step misaal ya diagram ke saath samjhayein."]},
}


NOT_TERMS = {"notes", "note", "example", "examples", "e.g", "eg", "i.e", "ie", "for example", "source", "ref",
             "reference", "see", "slide", "page", "figure", "fig", "table", "q", "a", "ans", "answer", "question"}
SKIP_IN_NOTES = GENERIC_HEADINGS - {"summary", "introduction", "intro", "overview", "conclusion", "conclusions",
                                    "example", "examples", "review", "recap"}


def _shorten(s, words=26):
    w = s.split()
    return s if len(w) <= words else " ".join(w[:words]) + " …"


def _definitions(text):
    out, seen = [], set()
    for _, lines in sections(text):
        for line in lines:
            m = DEF_RE.match(plain(line))
            if m and len(m.group("term").split()) <= 6:
                term = m.group("term").strip(" *")
                if (term.lower() in NOT_TERMS or re.match(r"^(lecture|week|chapter|unit|slide)\s*\d", m.group("rest"), re.I)
                        or len(m.group("rest").split()) < 2):
                    continue
                if term.lower() not in seen and term.lower() not in STOP:
                    seen.add(term.lower())
                    # "Term: meaning" -> meaning; "Term is a ..." -> the whole sentence
                    body = m.group("rest") if m.group("sep").strip() in (":", "–", "—", "-") else plain(line)
                    out.append((term, _shorten(body[:1].upper() + body[1:], 35)))
    return out


def _formulas(text):
    out = []
    for _, lines in sections(text):
        for line in lines:
            p = plain(line)
            if FORMULA_RE.search(p) and len(p) <= 160 and p not in out:
                out.append(p)
    return out


def _bold_term(line):
    m = DEF_RE.match(line)
    if m and len(m.group("term").split()) <= 6:
        t = m.group("term").strip(" *")
        return line.replace(t, f"**{t}**", 1) if "**" not in line else line
    return line


def offline_notes(text, style, language, lecture_title=""):
    """Study notes from the lecture text alone (no AI). Same four styles, labels in the chosen language."""
    L = OFFLINE_LABELS[language]
    secs = [(clean_heading(h or "") or (lecture_title or "Lecture"), [plain(x) for x in ls if plain(x)])
            for h, ls in sections(text)]
    title_key = (lecture_title or "").strip().lower()
    secs = [(h, list(dict.fromkeys(re.sub(r"^Notes:\s*", "", x) for x in ls))) for h, ls in secs
            if (ls or h) and h.lower() not in SKIP_IN_NOTES
            and not (h.lower() == title_key and all(len(x.split()) <= 8 for x in ls))]   # title slide
    # several slides with the same title ("... (cont.)") become one topic
    merged = {}
    for h, ls in secs:
        merged.setdefault(h, []).extend(x for x in ls if x not in merged.get(h, []))
    secs = [(h, ls) for h, ls in merged.items() if ls]
    out = [L["note"], ""]
    if not secs:
        return "\n".join(out + ["No text was found in this lecture."])
    if style == "Short & simple":
        for h, ls in secs:
            pick = sorted(ls, key=lambda x: (not DEF_RE.match(x), ls.index(x)))[:3]
            out += [f"## {h}"] + [f"- {_bold_term(_shorten(x, 24))}" for x in sorted(pick, key=ls.index)] + [""]
    elif style == "Exam revision":
        defs, forms = _definitions(text), _formulas(text)
        if defs:
            out += [f"## {L['defs']}"] + [f"- **{t}**: {_shorten(d, 30)}" for t, d in defs[:15]] + [""]
        if forms:
            out += [f"## {L['formulas']}"] + [f"- {f}" for f in forms[:12]] + [""]
        out += [f"## {L['topics']}"]
        for h, ls in secs:
            out += [f"- **{h}**: " + "; ".join(_shorten(x, 18).rstrip(".") for x in ls[:2]) + "."]
        names = [t["topic"] for t in offline_topics(text, lecture_title)] or [h for h, _ in secs]
        qs = []
        for i, a in enumerate(names[:7]):
            qs.append(L["q"][i % 4].format(a=a))
        out += ["", f"## {L['questions']}"] + [f"{i}. {q}" for i, q in enumerate(qs, 1)]
    elif style == "Concept-first":
        for h, ls in secs:
            first = next((x for x in ls if DEF_RE.match(x)), ls[0])
            out += [f"## {h}", f"**{L['idea']}:** {_bold_term(first)}"]
            rest = [x for x in ls if x != first]
            if rest:
                out += [f"**{L['details']}:**"] + [f"- {_bold_term(x)}" for x in rest]
            out += [""]
    else:  # Detailed: everything, organised by topic
        for h, ls in secs:
            out += [f"## {h}"] + [f"- {_bold_term(x)}" for x in ls] + [""]
    return "\n".join(out).strip() + "\n"


def make_notes(subject, lecture_title, text, style, language, use_ai=True, on_progress=None, **ai_kwargs):
    """
    Notes for one lecture. With AI: one request per part of the lecture (parts fit the free per-minute limit).
    If AI is off, not set up, or runs out part-way, the remaining parts are written offline, so there are
    always notes. Returns dict(content, source, model, tokens, message).
    """
    if not text.strip():
        return {"content": "", "source": "offline", "model": None, "tokens": 0,
                "message": "This lecture has no text yet."}
    if not use_ai:
        return {"content": offline_notes(text, style, language, lecture_title), "source": "offline", "model": None,
                "tokens": 0, "message": None}
    parts = chunks(text)
    ai_parts = parts[:config.AI_MAX_CHUNKS]
    written, tokens, model, problem, calls = [], 0, None, None, []
    for i, part in enumerate(ai_parts, 1):
        if on_progress:
            on_progress(i, len(ai_parts))
        try:
            reply, p, t = qg.chat(note_messages(subject, lecture_title, part, style, language, i, len(parts)),
                                  max_tokens=STYLE_TOKENS[style], temperature=0.3, **ai_kwargs)
        except qg.GenerationError as err:
            problem = str(err)
            break
        written.append(reply.strip())
        tokens += t
        model = p.label
        calls.append((p, t))
    if not written:
        return {"content": offline_notes(text, style, language, lecture_title), "source": "offline", "model": None,
                "tokens": 0, "message": problem, "calls": []}
    rest = "\n".join(parts[len(written):])
    content = "\n\n".join(written)
    if rest.strip():
        why = "the free AI limit was reached" if problem else "the lecture is very long"
        note = (f"\n\n---\n*The rest of this lecture was summarised without AI because {why}. "
                "Create the notes again later for AI notes of the whole lecture.*\n\n")
        body = offline_notes(rest, style, language, lecture_title).split("\n", 2)[-1]   # without the 'no AI' banner
        content += note + body
    return {"content": content.strip() + "\n", "source": "ai", "model": model, "tokens": tokens,
            "message": problem, "calls": calls}


def revision_sheet(subject, notes_rows):
    """Join saved notes of several lectures into one document (no AI request needed)."""
    out = [f"# {subject} - revision notes", ""]
    for r in notes_rows:
        out += [f"# Lecture {r['number']}: {r['title']}", "", r["content"].strip(), ""]
    return "\n".join(out)


# ============================================================ downloads
def _inline_html(s):
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", s)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


def to_html(markdown_text, title, subtitle=""):
    """Printable page (File -> Print -> Save as PDF), same look as the semester report."""
    from src.report import CSS
    body, in_list = [], None
    for raw in markdown_text.splitlines():
        line = raw.rstrip()
        m_b, m_n = re.match(r"^(\s*)[-*] (.*)$", line), re.match(r"^\s*\d+[.)] (.*)$", line)
        kind = "ul" if m_b else "ol" if m_n else None
        if in_list and kind != in_list:
            body.append(f"</{in_list}>")
            in_list = None
        if kind and not in_list:
            body.append(f"<{kind}>")
            in_list = kind
        if m_b:
            body.append(f"<li style='margin-left:{len(m_b.group(1)) * 8}px'>{_inline_html(m_b.group(2))}</li>")
        elif m_n:
            body.append(f"<li>{_inline_html(m_n.group(1))}</li>")
        elif line.startswith("### "):
            body.append(f"<h3>{_inline_html(line[4:])}</h3>")
        elif line.startswith("## "):
            body.append(f"<h2>{_inline_html(line[3:])}</h2>")
        elif line.startswith("# "):
            body.append(f"<h2 style='font-size:22px'>{_inline_html(line[2:])}</h2>")
        elif line.startswith("> "):
            body.append(f"<p class='note' style='margin-top:6px'>{_inline_html(line[2:])}</p>")
        elif line.strip() == "---":
            body.append("<hr>")
        elif line.strip():
            body.append(f"<p>{_inline_html(line)}</p>")
    if in_list:
        body.append(f"</{in_list}>")
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{CSS} p{{line-height:1.55}} code{{background:#f3f3f8;padding:1px 5px;border-radius:5px}}</style>"
            f"</head><body><div class='wrap'><div class='hero'><h1>{html.escape(title)}</h1>"
            f"<p>{html.escape(subtitle)}</p></div>{''.join(body)}"
            "<div class='note'>Made with NeuroLearn AI. Check AI-made notes against your lecture.</div></div></body></html>")


def _runs(paragraph, text):
    for part in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            paragraph.add_run(part[1:-1]).font.name = "Courier New"
        else:
            paragraph.add_run(part)


def to_docx(markdown_text, title):
    """Word file of the notes. Returns bytes."""
    import docx
    d = docx.Document()
    d.add_heading(title, 0)
    for raw in markdown_text.splitlines():
        line = raw.rstrip()
        m_b, m_n = re.match(r"^(\s*)[-*] (.*)$", line), re.match(r"^\s*\d+[.)] (.*)$", line)
        if m_b:
            style = "List Bullet 2" if len(m_b.group(1)) >= 2 else "List Bullet"
            _runs(d.add_paragraph(style=style), m_b.group(2))
        elif m_n:
            _runs(d.add_paragraph(style="List Number"), m_n.group(1))
        elif line.startswith("### "):
            d.add_heading(line[4:], 3)
        elif line.startswith("## "):
            d.add_heading(line[3:], 2)
        elif line.startswith("# "):
            d.add_heading(line[2:], 1)
        elif line.startswith("> "):
            p = d.add_paragraph()
            p.add_run(line[2:]).italic = True
        elif line.strip() and line.strip() != "---":
            _runs(d.add_paragraph(), line)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# ============================================================ study assistant (chatbot)
def _words(s):
    return [w[:-1] if len(w) > 4 and w.endswith("s") else w
            for w in re.findall(r"[a-z0-9]+", str(s).lower()) if len(w) >= 3 and w not in STOP]


def passages(lectures, max_chars=900):
    """Searchable pieces of every lecture: dict(label, text). lectures: rows with number, title, text."""
    out = []
    for lec in lectures:
        label = f"Lecture {lec['number']}: {lec['title']}"
        for head, lines in sections(lec.get("text") or ""):
            body = "\n".join(lines)
            start = 0
            while True:
                piece = body[start:start + max_chars]
                if piece.strip() or head:
                    out.append({"label": label, "heading": clean_heading(head or "") or None,
                                "text": (f"{head}\n" if head else "") + piece})
                start += max_chars
                if start >= len(body):
                    break
    return out


def search(question, items, k=4):
    """Best matching passages (BM25-style scoring, no extra libraries)."""
    q = set(_words(question))
    if not q or not items:
        return []
    docs = [Counter(_words(p["text"])) for p in items]
    avg = sum(sum(d.values()) for d in docs) / len(docs) or 1
    df = Counter(w for d in docs for w in set(d))
    scored = []
    for p, d in zip(items, docs):
        n = sum(d.values()) or 1
        s = sum(math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5)) * d[w] * 2.2 / (d[w] + 1.2 * (0.25 + 0.75 * n / avg))
                for w in q if d[w])
        if p.get("heading") and q & set(_words(p["heading"])):
            s *= 1.5
        if s > 0:
            scored.append((s, p))
    return [p for _, p in sorted(scored, key=lambda x: -x[0])[:k]]


ROMAN_URDU_WORDS = set("""ka ki ke ko kya kia kyun kyon kaise kese hai hain hy hn tha thi mein mai main mujhe mujhy
humein aap ap tum yeh ye woh wo aur ya nahi nai nahin kab kahan kitna kitne samjhao samjha samjhaen samjhayen batao
bataen btao bata krna karna karo kro karein kren hota hoti hote lekin magar sirf bhi tou toh ab phir kuch koi zara
chahiye chahye matlab farq""".split())


def looks_roman_urdu(text):
    """True when a question is written in Roman Urdu (Urdu in English letters)."""
    words = re.findall(r"[a-z]+", str(text).lower())
    hits = sum(w in ROMAN_URDU_WORDS for w in words)
    return hits >= 2 or (hits == 1 and len(words) <= 4)


def chat_messages(subject, question, found, history, lectures_shared=True):
    context = ""
    used = 0
    for p in found:
        if used + len(p["text"]) > config.AI_CHAT_CONTEXT_CHARS:
            break
        context += f"\n[{p['label']}]\n{p['text']}\n"
        used += len(p["text"])
    if not lectures_shared:
        source_rule = ("The student's lectures are private (not shared with you), so answer from general knowledge "
                       "of the subject.")
    elif context:
        source_rule = ("Use the lecture excerpts below when they answer the question, and say which lecture it is "
                       "from (for example 'Lecture 3'). If they do not cover it, say it is not in the uploaded "
                       f"lectures, then give a short correct general answer.\nLecture excerpts:\n{context}")
    else:
        source_rule = ("Nothing in the student's uploaded lectures matched this question; say so briefly, then give "
                       "a short correct general answer.")
    msgs = [{"role": "system", "content":
             f"You are the study assistant inside NeuroLearn for the subject '{subject}'. Help a university student "
             "understand and prepare. Be clear and short (under 200 words unless the student asks for more), use "
             "bullet points and simple examples, and bold the key terms. Reply in the same language as the student's "
             "question (English or Roman Urdu); keep technical terms in English. " + source_rule}]
    for m in history[-6:]:
        msgs.append({"role": m["role"], "content": str(m["content"])[:1500]})
    q = question[:1000]
    if looks_roman_urdu(question):   # models drift to English (especially after English answers): say it plainly
        q += ("\n\n(Answer in Roman Urdu - Urdu written in English letters, e.g. 'Ye algorithm check karta hai ke "
              "...' - and keep technical terms and formulas in English.)")
    msgs.append({"role": "user", "content": q})
    return msgs


def answer(subject, question, lectures, history=(), use_ai=True, lectures_shared=True, **ai_kwargs):
    """
    Reply to a student's question. Returns dict(text, source, sources, provider, tokens).
    Without AI it shows the matching parts of the lectures, so the student still gets help.
    """
    found = search(question, passages(lectures)) if lectures else []
    labels = list(dict.fromkeys(p["label"].split(":")[0] for p in found))
    if use_ai:
        try:
            text, p, tokens = qg.chat(chat_messages(subject, question, found if lectures_shared else [],
                                                    list(history), lectures_shared),
                                      max_tokens=1000, temperature=0.3, **ai_kwargs)
            return {"text": text, "source": "ai", "sources": labels if lectures_shared else [], "provider": p,
                    "tokens": tokens}
        except qg.GenerationError as err:
            why = str(err)
    else:
        why = None
    if found:
        lines = [("AI is not available right now, so here is what your lectures say about this:"
                  if use_ai else "Here is what your lectures say about this:"), ""]
        for p in found[:3]:
            body = "\n".join(f"> {x}" for x in _shorten(p["text"].replace("\n", " · "), 110).split("\n"))
            lines += [f"**{p['label']}**" + (f" — {p['heading']}" if p.get("heading") else ""), body, ""]
        text = "\n".join(lines)
    elif lectures:
        text = ("I could not find this in your uploaded lectures. Try other key words (for example the term your "
                "teacher used), or look at the notes of the lecture.")
    else:
        text = "Upload your lectures in the Lectures tab, and I can search them for you."
    if why and "add a free API key" in why:
        text += "\n\n*To get full AI answers, add a free AI key (see the README).* "
    return {"text": text, "source": "offline", "sources": labels, "provider": None, "tokens": 0}
