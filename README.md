# NeuroLearn AI

**An adaptive student learning intelligence system using artificial neural networks and deep learning.**

A student enters their subjects, each subject's syllabus, every mark they receive (quizzes,
assignments, labs, mid-terms, projects, finals) with the topics it covered, and a log of how many
hours they studied each topic. NeuroLearn then shows:

* which syllabus topics are **ready**, **in progress**, **weak** or **not started**, with a preparation %
* how prepared they were for each assessment versus the marks they got
* a **forecast of coming marks** (LSTM), the **chance of passing** (MLP) and a **pattern check** (Autoencoder),
  from neural networks trained on the Open University Learning Analytics Dataset (OULAD)
* an expected grade and semester GPA, a 7-day study plan and a downloadable report

**Workflow for one subject:** add the subject → upload its lectures (PDF / PPTX / DOCX) → review the topics found in
each lecture → paste the CLOs from the course outline and link them to topics → add an exam with the lectures it
covers (e.g. *Mid-term: lectures 1-7*) → prepare: tick lectures *Studied* / *Revised*, make notes, take quizzes from
your lectures, follow the plan until the exam and its checklist.

The interface is a local Streamlit app with a "liquid glass" design in light and dark mode, plus an
instructor view.

> Decision-support prototype: every output is an estimate, to be reviewed by people.

---

## 1. Quick start (Mac / Linux)

```bash
cd NeuroLearn-AI-V2
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python -m scripts.run_all --sample              # synthetic data, under a minute
python -m streamlit run app/streamlit_app.py
```

Sign in with **student01** … **student12** or **instructor**; the password is **demo123**.
You can also create your own account. Windows: `python` instead of `python3`, `venv\Scripts\activate`.

## 2. Free AI: quiz, lecture notes and the study assistant (one-time setup)

The Quiz, Notes and Ask AI tabs (and topic suggestions from lectures) use a free, open-source AI model. You need one free key:

1. Go to **https://console.groq.com/keys**, sign in (free, no card) and click **Create API Key**. Copy the key.
2. In the project folder, copy `.env.example` to a new file named **`.env`**:
   ```bash
   cp .env.example .env
   ```
3. Open `.env` in a text editor and paste your key after the `=` sign: `GROQ_API_KEY=gsk_...` (no spaces, no quotes). Save.
4. Restart the app. A subject's Quiz tab now shows *"Questions by gpt-oss 120B via Groq (free)"*.

Optional backup: a free OpenRouter key (https://openrouter.ai/keys) as `OPENROUTER_API_KEY=` in the same file, or
Ollama (https://ollama.com, then `ollama pull llama3.2:3b`) for offline use. `.env` is in `.gitignore`: never share
or commit it. **Without any key the app still works**: topics come from slide titles, notes are made from the
lecture text itself, *Ask AI* shows the matching parts of your lectures, and you can type quiz questions in under
*Manage questions*.

**Free limits.** A free Groq key gives about **100 requests a day and 8,000 tokens a minute per model**; the app
uses three models (gpt-oss 120B → gpt-oss 20B → Qwen 3.8 27B), so about 300 requests a day. To stay inside them:
one request per lecture for topics, notes only when you press *Create notes* (one request per ~12,000 characters of
lecture) and then saved, so they are never made twice; when the per-minute limit is hit the app waits once (up to
30 s), and if the limit is still reached the rest is done without AI. *AI requests today* is shown on the Lectures,
Notes and Ask AI tabs.

After **sign-up** a short onboarding step lets you add all your subjects one after another (name, code, credit
hours, semester start, teacher), then *Done*.

Starting the app also adds the new tables and columns (quiz, lectures, notes, AI usage, teacher, AI privacy, CLOs, exams, checklist, question tags) to an
existing `data/neurolearn.db` (nothing is deleted or reset). After updating the code, **restart the app**.

## 2b. Real OULAD data

1. Download OULAD: https://archive.ics.uci.edu/dataset/349 (or https://research.stem.open.ac.uk/ouanalyse/open-dataset-more/).
2. Empty `data/raw/` (also delete `SYNTHETIC_DATA.txt`).
3. Copy in `courses.csv, assessments.csv, studentInfo.csv, studentRegistration.csv, studentAssessment.csv`
   (`studentVle.csv` / `vle.csv` - click data - are not used).
4. `python -m scripts.run_all`, then restart the dashboard.

Licence CC BY 4.0. Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics dataset.* Scientific Data, 4, 170171.

## 3. Pipeline

| Step | Command | Output |
|---|---|---|
| Prepare data | `python -m scripts.prepare_data` | `data/processed/dataset.joblib`, `reports/data_report.json` |
| Train models | `python -m scripts.train_models` | `models/*.pt`, `reports/metrics.json`, `reports/figures/*.png` |
| Demo database | `python -m scripts.seed_demo --reset` | `data/neurolearn.db` |
| Tests | `python -m pytest -q` | 71 automated checks (AI mocked, no internet needed) |
| Dashboard | `python -m streamlit run app/streamlit_app.py` | local web app |

## 4. The app

**Student**
| Page | Contents |
|---|---|
| Home | Expected GPA, hours studied this week, topics ready, upcoming exams and work (with exam readiness), a card per subject (readiness ring, forecast, chance of passing, grade, *Open workspace*), 14-day study chart, **➕ Add subject** |
| Subjects (workspace) | Pick a subject at the top (**➕ Add subject** always next to it), then tabs: **Overview** (readiness ring, next exam countdown, lectures taught / studied / revised, CLO readiness vs weight with Bloom level, *What is missing* grouped by lecture, preparation table, AI predictions, trends, pattern check, advice, subject details / delete) · **Lectures** (upload PDF / PPTX / DOCX / photos, review suggested topics, tick *Taught* / *Studied* / *Revised*, topics ready per lecture, edit or paste lecture text, privacy switch, all syllabus topics) · **Notes** (notes from a lecture in 4 styles: *Short & simple*, *Exam revision*, *Detailed*, *Concept-first*; in English or Roman Urdu; edit, download as Word / printable PDF / Markdown; whole-subject revision sheet) · **Ask AI** (study assistant that answers from your lectures and names the lecture; English or Roman Urdu) · **CLOs** (paste CLOs from the course outline, check / edit them, weight check, link each CLO to topics with AI or by hand, readiness per CLO) · **Assessments** (add marks / upcoming work, link an assessment to an exam, timeline, results, CSV import) · **Exam prep** (add exams with the lectures they cover - a *from-to* range plus exceptions; countdown, exam readiness, per-lecture table, CLO readiness and missing topics inside the exam, *Plan until exam*, checklist, printable prep sheet, linked assessments) · **Quiz** (modes *One topic* / *One lecture* / *Whole exam*: questions made from your lecture text at the CLO's Bloom level and tagged with lecture, CLO and level; mixed quizzes of 10 with more from weak topics; results by topic and by CLO; Python practice) · **Study log** (log sessions for this subject, heatmap, streak, hours by topic) |
| Study planner | Upcoming exams with readiness, daily hours → 7-day plan across subjects, priority list with reasons, semester report download (HTML, prints to PDF) |
| Settings | Profile, grading scale (editable), privacy |
| Model analytics / About | Evaluation, fairness, data provenance, reproducibility; architecture and responsible use |

**Instructor**: class overview (readiness by subject, readiness vs chance of passing, heatmap, CSV
export), review queue with notes, model analytics, about. Students who turn sharing off appear only in totals.

## 4b. Online version (Vercel + Supabase)

The same code runs in two places. With no `DATABASE_URL` it uses the SQLite file on
your laptop. With `DATABASE_URL` set it uses PostgreSQL (Supabase).

1. **Supabase**: create a project (region: Mumbai), then Connect > Transaction pooler and copy the URI.
2. **Vercel**: Add New > Project, import this repository. Vercel finds the `Dockerfile` by itself.
3. Add these Environment Variables in Vercel, then Deploy:

| Name | Value |
|---|---|
| `DATABASE_URL` | the Supabase URI, with your database password in it |
| `INSTRUCTOR_PASSWORD` | a password you choose for the `instructor` account |
| `GROQ_API_KEY` | your free Groq key (quiz, notes, Ask AI) |
| `AI_DAILY_LIMIT` | optional: AI requests per student per day (default 25) |

The first start creates the tables and the demo students. Never put these values in the repository.

Limits online: 4 MB per uploaded file, only the text of a lecture is kept (not the original file),
the page reconnects about every 5 minutes, and the first visit after a quiet time is slower.

Tests on PostgreSQL (this **wipes** that database): `TEST_DATABASE_URL=postgresql://... pytest -q`

## 5. How it works

**Neural networks (trained on OULAD, PyTorch)**

| Model | Input | Output | Evaluation |
|---|---|---|---|
| MLP | 17 features from the first 10 weeks: submissions, missed and late work, assignment / quiz averages, lowest / latest marks, trend, previous attempts, credit load | chance of passing (1 − probability of Fail/Withdraw) | accuracy, precision, recall, F1, ROC-AUC, PR, calibration vs majority-class and logistic-regression baselines |
| LSTM | 10 weeks × 7 weekly features | average marks of the coming assessments | MAE, RMSE, R², % within ±10 vs persistence, mean and linear-regression baselines |
| Autoencoder | the same 17 features | reconstruction error; above the 95th percentile of validation error = unusual pattern | error distribution, flag rate, proxy check |

**Mapping app data to the models.** Assignments, labs, mid-terms, projects and presentations are read as
OULAD tutor-marked assessments; quizzes and activities as computer-marked assessments. Final exams are not
inputs (in OULAD the final exam belongs to the outcome). Each assessment is placed in its week since the
subject's start date; work after week 10 is counted in week 10. OULAD credits ≈ 4 × semester credit hours.
One shared function (`items_to_weekly`) builds model inputs for both training and the app, and a test checks
they match.

**Preparation engine (transparent rules, `src/preparation.py`)**
* coverage = max(hours ÷ planned hours, **0.5** if a lecture with the topic is ticked *Studied*, **0.8** if *Revised*),
  capped at 1 (*Taught* gives no credit); understanding = (average of last 3 ratings − 1) ÷ 4
* study preparation = 0.65 × coverage + 0.35 × understanding
* marks = average marks % of graded work tagged with the topic; quiz = average of the **last 3** Quiz-tab scores
* preparation (study + evidence):

  | Evidence on the topic | Preparation |
  |---|---|
  | marks and quiz | 0.5 × study + 0.3 × marks + 0.2 × quiz |
  | marks only | 0.6 × study + 0.4 × marks |
  | quiz only | 0.7 × study + 0.3 × quiz |
  | neither | study |
* status: Not started (no study hours, no studied/revised lecture, no marks **and** no quiz attempts) · Weak < 50% ·
  In progress 50-74% · Ready ≥ 75%
* **CLO readiness** = importance-weighted mean preparation of the topics linked to the CLO (Low 1, Medium 2, High 3)
* **subject readiness** = with CLOs: CLO-weight-weighted mean of CLO readiness (CLOs without linked topics are left
  out; equal weights if none are given); without CLOs: importance-weighted mean of topic preparation
* *prepared vs marks* uses study preparation **on the assessment date** (marks and quiz excluded, so it is not circular)
* *personal pattern*: a line fitted to the student's own (preparation, marks) pairs once there are 3+

**Quiz-tab questions (`src/question_gen.py`)**. When a subject is added or its syllabus is saved, every topic
with fewer than 5 questions gets 5 new multiple-choice questions (one AI request per topic, progress bar). Opening a
topic without questions creates them on the spot; *New questions* adds 5 more, sending the existing ones so they are
not repeated. The model must reply in strict JSON; every item is checked (4 different non-empty options, answer
index 0-3, question and explanation present, no repeats) and invalid items are dropped; with fewer than 3 valid
items it retries once, and on any error (rate limit, timeout, bad key) it moves to the next provider:
**Groq** (`openai/gpt-oss-120b`, then `openai/gpt-oss-20b`, then `qwen/qwen3.8-27b`) → **OpenRouter** (`openrouter/free`) → **Ollama** on this computer
(`llama3.2:3b`). Models are set in `src/config.py`. Questions are stored in SQLite (`topic_questions`), so each topic
is generated once. AI questions are marked *AI-generated* and can be wrong: report or edit them.

**Lectures, notes and the study assistant (`src/lectures.py`)**.
* *Text*: read on this computer: PPTX slide titles, bullet points, tables and speaker notes (python-pptx); DOCX headings,
  lists and tables (python-docx); PDF text with headings guessed and repeated headers/footers removed (pypdf). Photos
  are read only by an AI model that can see images (the free Groq key used here has none), otherwise the photo is kept
  with *text not extracted* and you can paste its text. Lectures are numbered from the file name (*Lecture 05 - x.pdf*
  → 5) and titled from the first slide/heading. Files are saved in `data/uploads/<user>/<subject>/` (not in git).
* *Topics*: AI gets the condensed lecture (headings + first lines, max 14,000 characters) and the syllabus topic names,
  and returns 5-12 topics as JSON; without AI the slide titles / headings are used (generic ones like *Outline*,
  *References*, *Thank you* are skipped). You review them; a name equal to a syllabus topic (case ignored) is linked
  to it, new names are added to the syllabus and get quiz questions.
* *Notes*: the lecture is split into parts of at most 12,000 characters at slide/heading boundaries (max 6 parts with
  AI; longer lectures get the rest without AI). The model must use only the lecture text. Without AI: key definitions
  (lines like *Term: meaning* / *X is a ...*), formulas, every topic's points, and template exam questions.
* *Ask AI*: your question is matched against all lecture passages (BM25 word scoring); the best ones (max 6,000
  characters) and the last 6 messages are sent with it, and the answer names the lecture. With *Allow AI to read my
  lectures* off, no lecture text is sent (general answers only) and notes are made without AI.

**CLOs (`src/clos.py`)**. Pasted text is read line by line: the code (*CLO1*, *CLO-2*, *CLO 3*), Bloom level (C1-C6,
P1-P7, A1-A5, or *Bloom: Apply*), GA / PLO, SDG and weight %, from sentences, Word tables (tabs) or `|` tables; text
without codes becomes CLO1, CLO2, …; a missing Bloom level is estimated from the first verb (*Design* → C6, *Apply* →
C3). You check the result in a table; weights that do not add up to 100% are flagged. Links: AI gets the CLO texts and
topic names (not lecture text) and returns JSON, names are matched to your topics (small typos allowed); without AI a
topic goes to the CLO that shares the most words with it. You edit the links before saving.

**Exams (`src/exams.py`)**.
* *Scope*: the topics linked to the exam's lectures (no lectures chosen = every topic).
* *Exam readiness*: the subject-readiness rule applied to the scope only - with CLOs, CLO-weight-weighted readiness of
  the CLOs that have topics in the exam (each CLO uses only its in-scope topics); otherwise importance-weighted
  preparation of the scope's topics.
* *Plan until exam*: priority = (1 − preparation) × importance/3 × (1 + CLO weight/100), where CLO weight is the
  largest weight of the CLOs the topic is linked to (0 if none); the planner above then fills every day from today to
  the day before the exam (max 60 days) with your daily study hours, topics of this exam only.
* *Checklist*: suggested items (*Revise lecture N* for each lecture, *Fix weak topic* for each not-started / weak
  topic, a whole-exam quiz, the prep sheet) plus your own; ticks are saved. The prep sheet is one HTML page (print to
  PDF) with the lecture table, CLO readiness, missing topics, the full plan and the checklist.

**Lecture-based quiz.** Creating questions for a topic sends the best-matching passages of the lectures that cover it
(max 3,000 characters, only while *Allow AI to read my lectures* is on) and asks for questions at the Bloom level of
the topic's CLO (the CLO with the largest weight): C1 recall, C2 explain / compare, C3 apply to a small case, C4
analyse a scenario or trace, C5 choose the best approach, C6 design for given requirements. Questions are tagged with
lecture, CLO and level. *One lecture* and *Whole exam* quizzes pick 10 questions; each pick chooses a topic with
weight 1 + 2 × (1 − preparation), so weak topics get more. A mixed quiz is saved as one attempt per topic, so each
topic's share counts toward its preparation (the existing quiz rule). Results by CLO: a question counts for every
CLO its topic is linked to.

**Planner priority** = (1 − preparation) × importance/3, +0.15 if an upcoming assessment or exam within 14 days covers
the topic, +0.10 if its last marks were below 50%, ×1.2 if the final exam is within 21 days, ×1.1 if the chance
of passing is below 50%. Hours are given in priority order (earlier deadlines first), up to 2 h per topic per day.

**Grades.** Default scale A ≥ 85 (4.0), B+ ≥ 80 (3.5), B ≥ 75 (3.0), C+ ≥ 70 (2.5), C ≥ 60 (2.0), F; editable in
Settings. Expected grade uses the LSTM forecast; GPA is credit-hour weighted.

**Leakage protection.** Test set = latest OULAD presentation (2014J); its students are removed from training;
train/validation split by student; scalers fitted on training data only; inputs only from the first 10 weeks.

**Uncertainty and explanations.** Monte-Carlo dropout (30 runs) gives ranges. Occlusion analysis shows which
inputs move the chance of passing.

**Privacy.** Lecture files never leave this computer; lecture text (for topics, notes, the study assistant and
quiz questions) goes to the AI provider only while *Allow AI to read my lectures* is on (per subject, default on).
CLO links send only CLO texts and topic names. With the switch off, or with no AI available, every feature still
works without AI. The free providers' own terms apply to what is sent. Salted PBKDF2 password hashes; students control instructor access; demo students use anonymised
OULAD test records for marks, with synthetic syllabus, study logs and quiz attempts.

## 6. Requirement checklist (proposal)

| ID | Requirement | Where |
|---|---|---|
| FR-01 | Import and validate data | `data_loader.py`; marks CSV import; *Model analytics → Data* |
| FR-02 | Train and save three models | `train.py` → `models/` |
| FR-03 | Predictions on new inputs | every new mark or what-if re-runs the saved models |
| FR-04 | Topic-level gaps | syllabus preparation, planner, topic quiz |
| FR-05 | Learning trends | Subjects → Overview → Trends; Home; Subjects → Study log |
| FR-06 | Local persistence | `database.py` (SQLite) |
| FR-07 | Model evaluation | *Model analytics*, `reports/figures/` |

## 7. Project structure

```
app/streamlit_app.py   all pages, sign-in, navigation
app/ui.py              liquid-glass design system (light / dark), charts theme, rings, tables
src/config.py          settings          src/data_loader.py   OULAD loading + validation
src/features.py        weekly inputs     src/preprocess.py    scalers
src/models.py          MLP, LSTM, AE     src/train.py         training + evaluation
src/inference.py       predictions, uncertainty, explanations
src/preparation.py     topic status, readiness, prep vs marks, priorities, planner
src/grades.py          grades + GPA      src/recommend.py     advice
src/report.py          HTML report       src/database.py      SQLite
src/quiz_bank.py       Python practice questions
src/question_gen.py    free AI: quiz questions + shared chat helper (Groq → OpenRouter → Ollama)
src/lectures.py        lecture text extraction, topics, notes (AI + offline), study assistant, downloads
src/clos.py            CLO parsing, Bloom levels, CLO-topic links (AI + offline)
src/exams.py           exam scope, exam readiness, plan until exam, checklist, mixed quiz, prep sheet
scripts/               make_sample_data, prepare_data, train_models, seed_demo, run_all
tests/                 automated checks (pipeline, topic quiz, workspace, lectures, CLOs, exams)
```
