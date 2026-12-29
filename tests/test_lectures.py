"""
Lectures (phase 2): text extraction from small generated files, topics, notes with and without AI,
the study assistant, storage. AI is mocked - no network.
Run:  python -m pytest -q
"""
import io
from types import SimpleNamespace

import pytest

from src import config, database as db, lectures as lec, question_gen as qg


# ----------------------------------------------------------------- sample files
def make_pptx():
    from pptx import Presentation
    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "Deadlocks in Operating Systems"
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Outline"
    s.placeholders[1].text_frame.text = "Conditions\nPrevention"
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Necessary Conditions"
    tf = s.placeholders[1].text_frame
    tf.text = "Mutual exclusion: only one process can use a resource at a time"
    tf.add_paragraph().text = "Hold and wait"
    s.notes_slide.notes_text_frame.text = "All four must hold together."
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Banker's Algorithm"
    s.placeholders[1].text_frame.text = "Need = Max - Allocation"
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def make_docx():
    import docx
    d = docx.Document()
    d.add_heading("Lecture 2: Perceptron", 1)
    d.add_paragraph("A perceptron is a single artificial neuron that makes a binary decision.")
    d.add_heading("Activation Function", 2)
    d.add_paragraph("Step function outputs 1 when the weighted sum is positive.", style="List Bullet")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def make_pdf():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(buf) as pdf:
        for title, body in [("Paging", "Paging divides memory into fixed size frames."),
                            ("Page Replacement", "LRU replaces the least recently used page.")]:
            fig = plt.figure(figsize=(8, 5))
            fig.text(0.1, 0.8, title, fontsize=20)
            fig.text(0.1, 0.6, body, fontsize=12)
            pdf.savefig(fig)
            plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------- extraction
def test_extract_pptx_titles_bullets_and_notes():
    r = lec.extract(make_pptx(), "Lecture 03 - Deadlocks.pptx")
    assert r["error"] is None and r["kind"] == "pptx"
    assert r["title"] == "Deadlocks in Operating Systems"
    assert "## Necessary Conditions" in r["text"] and "- Hold and wait" in r["text"]
    assert "Notes: All four must hold together." in r["text"]
    assert lec.guess_number("Lecture 03 - Deadlocks.pptx") == 3
    assert lec.guess_number("OS_lec7.pdf") == 7 and lec.guess_number("notes.pdf") is None


def test_extract_docx_and_pdf():
    d = lec.extract(make_docx(), "ann.docx")
    assert d["error"] is None and "## Lecture 2: Perceptron" in d["text"] and "### Activation Function" in d["text"]
    assert "- Step function outputs 1" in d["text"]
    p = lec.extract(make_pdf(), "paging.pdf")
    assert p["error"] is None and "Paging divides memory" in p["text"] and "LRU" in p["text"]


def test_extract_handles_bad_files_and_photos():
    assert lec.extract(b"not a real file", "x.pptx")["error"].startswith("could not read")
    assert lec.extract(b"\x89PNG", "board.png") == {"kind": "png", "text": "", "title": None, "error": None}
    assert "not supported" in lec.extract(b"", "a.exe")["error"]


# ----------------------------------------------------------------- topics
def test_offline_topics_skip_generic_headings_and_duplicates():
    text = lec.extract(make_pptx(), "l3.pptx")["text"] + "\n## Necessary Conditions (cont.)\n- Circular wait"
    names = [t["topic"] for t in lec.offline_topics(text, "Deadlocks in Operating Systems")]
    assert names == ["Necessary Conditions", "Banker's Algorithm"]


def fake_chat(reply):
    calls = []

    def factory(p):
        def create(**kw):
            calls.append(kw)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
                                   usage=SimpleNamespace(total_tokens=321))
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return factory, calls


P = qg.Provider("Groq", "https://g.invalid", "openai/gpt-oss-120b", "secret-key-1")


def test_ai_topics_parsed_and_offline_fallback():
    factory, calls = fake_chat('```json\n{"topics": [{"topic": "Deadlock prevention", "description": "break a '
                               'condition"}, {"topic": "Outline"}, {"topic": "deadlock prevention"}]}\n```')
    r = lec.suggest_topics("OS", "L3", "## A\n- b", ["Paging"], provider_list=[P], client_factory=factory)
    assert r["source"] == "ai" and [t["topic"] for t in r["topics"]] == ["Deadlock prevention"]
    assert calls[0]["reasoning_effort"] == "low" and "Paging" in calls[0]["messages"][1]["content"]
    r = lec.suggest_topics("OS", "L3", "## Paging\n- frames", [], provider_list=[])       # no AI set up
    assert r["source"] == "offline" and r["topics"][0]["topic"] == "Paging" and "API key" in r["message"]


def test_save_lecture_topics_merges_with_syllabus(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    db.init_db()
    with db.connect() as con:
        uid = db.create_user(con, "u1", "U", "student", "secret1")
        sid = db.add_subject(con, uid, "OS", "", 3, "2026-09-01")
        db.add_topics(con, sid, ["Paging"])
        lid = db.add_lecture(con, uid, sid, db.next_lecture_number(con, sid), "L1", "2026-09-02", "a.pdf", None, "pdf", "x")
        assert db.save_lecture_topics(con, sid, lid, ["  paging ", "Deadlocks", "Deadlocks"]) == (1, 2)
        assert db.get_topics(con, sid)["name"].tolist() == ["Paging", "Deadlocks"]
        assert sorted(db.get_lecture_topics(con, sid)["name"]) == ["Deadlocks", "Paging"]
        assert db.next_lecture_number(con, sid) == 2
        db.save_lecture_notes(con, lid, "Detailed", "English", "v1", "offline")
        db.save_lecture_notes(con, lid, "Detailed", "English", "v2", "ai", "m")        # same style: replaced
        assert db.get_lecture_notes(con, lid)["content"].tolist() == ["v2"]
        db.log_ai_usage(con, uid, "notes", "Groq", "m", 500)
        assert int(db.ai_usage_today(con, uid)["requests"].sum()) == 1
        db.delete_subject(con, sid, uid)                                               # cascades to lectures
        assert db.get_lectures(con, sid).empty and db.get_lecture_notes(con, lid).empty


# ----------------------------------------------------------------- notes
LECTURE = ("## Necessary Conditions\n- Mutual exclusion: only one process can use a resource at a time\n"
           "- Hold and wait\n## Banker's Algorithm\n- Need = Max - Allocation\n"
           "- Deadlock avoidance is a method that checks every request before granting it")


@pytest.mark.parametrize("style", list(lec.STYLES))
@pytest.mark.parametrize("language", lec.LANGUAGES)
def test_offline_notes_every_style_and_language(style, language):
    out = lec.offline_notes(LECTURE, style, language, "Deadlocks")
    assert out.startswith("> ") and "Necessary Conditions" in out or "Mutual exclusion" in out
    if style == "Exam revision":
        assert "Need = Max - Allocation" in out and ("Likely exam questions" in out or "Exam mein" in out)
    if language == "Roman Urdu":
        assert "AI ke baghair" in out


def test_ai_notes_with_fallback_when_limit_reached(monkeypatch):
    monkeypatch.setattr(config, "AI_CHUNK_CHARS", 80)               # force several parts
    answers = iter(["## Part one notes", None])

    def factory(p):
        def create(**kw):
            a = next(answers)
            if a is None:
                err = type("RateLimitError", (Exception,), {})("429")
                raise err
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=a))],
                                   usage=SimpleNamespace(total_tokens=100))
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(config, "AI_WAIT_SECONDS", 0)                # do not wait in tests
    r = lec.make_notes("OS", "L3", LECTURE, "Short & simple", "English", provider_list=[P], client_factory=factory)
    assert r["source"] == "ai" and r["content"].startswith("## Part one notes")
    assert "without AI because the free AI limit was reached" in r["content"]
    assert "Banker" in r["content"]                                  # the rest is still covered, offline
    r = lec.make_notes("OS", "L3", LECTURE, "Detailed", "Roman Urdu", use_ai=False)
    assert r["source"] == "offline" and "Mutual exclusion" in r["content"]


def test_notes_prompt_style_language_and_parts():
    m = lec.note_messages("OS", "L3", "text", "Exam revision", "Roman Urdu", 1, 2)
    u = m[1]["content"]
    assert "Likely exam questions" in u and "Roman Urdu" in u and "part 1 of 2" in u and "Do not add an exam" in u


def test_chat_waits_once_for_per_minute_limit():
    tries, waited = [], []

    class RL(Exception):
        status_code = 429
        response = SimpleNamespace(headers={"retry-after": "3"})

    def factory(p):
        def create(**kw):
            tries.append(1)
            if len(tries) == 1:
                raise RL()
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="<think>x</think>Hi"))],
                                   usage=None)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    text, p, tokens = qg.chat([{"role": "user", "content": "q"}], provider_list=[P], client_factory=factory,
                              on_wait=waited.append, sleep=lambda s: None)
    assert text == "Hi" and waited == [4] and len(tries) == 2


def test_chunks_keep_everything():
    text = "\n".join(f"## T{i}\n- " + "word " * 30 for i in range(20))
    parts = lec.chunks(text, size=500)
    assert all(len(p) <= 500 for p in parts) and sum(p.count("## T") for p in parts) == 20


# ----------------------------------------------------------------- study assistant
LECTURES = [{"number": 3, "title": "Deadlocks", "text": LECTURE},
            {"number": 4, "title": "Paging", "text": "## Paging\n- Paging divides memory into frames"}]


def test_search_finds_the_right_lecture():
    found = lec.search("what is the bankers algorithm need allocation", lec.passages(LECTURES))
    assert found and found[0]["label"].startswith("Lecture 3")


def test_assistant_with_ai_and_without():
    factory, calls = fake_chat("**Banker's algorithm** checks requests (Lecture 3).")
    r = lec.answer("OS", "Explain banker's algorithm", LECTURES, provider_list=[P], client_factory=factory)
    assert r["source"] == "ai" and r["sources"] == ["Lecture 3"]
    assert "Need = Max - Allocation" in calls[0]["messages"][0]["content"]       # grounded in the lecture
    r = lec.answer("OS", "Explain banker's algorithm", LECTURES, provider_list=[])  # no AI: lecture excerpts
    assert r["source"] == "offline" and "Lecture 3: Deadlocks" in r["text"]
    factory, calls = fake_chat("General answer")
    lec.answer("OS", "banker", LECTURES, lectures_shared=False, provider_list=[P], client_factory=factory)
    assert "Need = Max" not in str(calls[0]["messages"])                         # privacy: no lecture text sent


# ----------------------------------------------------------------- downloads and files
def test_exports_and_file_safety(tmp_path, monkeypatch):
    md = "## Topic\n- **Key** term `x=1`\n1. Question\n> note"
    assert "<b>Key</b>" in lec.to_html(md, "Notes") and "<ol>" in lec.to_html(md, "Notes")
    import docx
    d = docx.Document(io.BytesIO(lec.to_docx(md, "Notes")))
    assert any("Key" in p.text for p in d.paragraphs)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    path = lec.save_upload(1, 2, "../../evil name?.pdf", b"x", "20260101")
    assert path.parent == tmp_path / "uploads" / "1" / "2" and path.name == "20260101_evil_name.pdf"
    outside = tmp_path / "keep.txt"
    outside.write_text("x")
    lec.remove_file(outside)                                                     # never deletes outside uploads
    assert outside.exists()
    lec.remove_file(path)
    assert not path.exists()


def test_fixes_found_in_the_live_check():
    assert lec.guess_title("Lecture 06 - Memory.docx", "Lecture 6: Memory Management") == "Memory Management"
    assert lec.clean_heading("What is a Deadlock?") == "Deadlock"
    assert lec.looks_roman_urdu("paging aur segmentation mein farq batao")
    assert not lec.looks_roman_urdu("Explain the hold and wait condition")
    factory, calls = fake_chat("Jawab")
    lec.answer("OS", "deadlock kya hai", LECTURES, provider_list=[P], client_factory=factory)
    assert "Answer in Roman Urdu" in calls[0]["messages"][-1]["content"]
    notes = lec.offline_notes("## Deadlocks\n- Operating Systems - Lecture 5\n## Outline\n- a\n## Topic\n"
                              "- Notes: Example: cars on a bridge\n- Deadlock: processes wait forever",
                              "Exam revision", "English", "Deadlocks")
    assert "Outline" not in notes and "Lecture 5" not in notes and "**Notes**" not in notes
