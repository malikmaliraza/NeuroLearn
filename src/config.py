"""
Central configuration for NeuroLearn AI.
Every script reads its paths and settings from here, so experiments are reproducible.
"""
import os
from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"            # put the OULAD CSV files here
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
# SQLite database for the app. NEUROLEARN_DB can point to another file (e.g. a copy for testing).
DB_PATH = Path(os.environ.get("NEUROLEARN_DB") or ROOT / "data" / "neurolearn.db")
# Demo students (no real people) used to fill an empty online database
DEMO_SEED_PATH = ROOT / "data" / "demo_seed.db"

# ---------- Reproducibility ----------
SEED = 42

# ---------- Prediction setup (fixed BEFORE building features) ----------
# We only use information from the first CUTOFF_WEEKS weeks of a course.
# Everything the models predict happens AFTER this cutoff, so no future data leaks in.
CUTOFF_WEEKS = 10
CUTOFF_DAY = CUTOFF_WEEKS * 7

# MLP target: "at risk" = final_result is Fail or Withdrawn (1), Pass/Distinction (0).
RISK_LABELS = {"Fail": 1, "Withdrawn": 1, "Pass": 0, "Distinction": 0}

# LSTM target: average score of the student's assessments submitted AFTER the cutoff.

# Chronological test set: the latest course presentation is held out completely.
TEST_PRESENTATION = "2014J"
VAL_FRACTION = 0.15

# ---------- Weekly features (one row per student-course-week) ----------
# Only ACADEMIC PERFORMANCE is used: what was due, what was submitted, and the marks.
# "Assignments" = OULAD Tutor Marked Assessments (TMA)
# "Quizzes"     = OULAD Computer Marked Assessments (CMA)
# Each assessment is placed in the week it was DUE.
WEEKLY_FEATURES = [
    "assignments_due",        # assignments due this week
    "assignments_submitted",  # how many of them were submitted (before the cutoff)
    "assignment_marks",       # average marks of the submitted ones, % (0 if none)
    "quizzes_due",            # quizzes due this week
    "quizzes_attempted",      # how many of them were attempted
    "quiz_marks",             # average quiz marks, % (0 if none)
    "late_submissions",       # submitted after the due date
]

# Static (non-demographic) features. Demographics are NOT model inputs;
# they are only used afterwards for the fairness check.
STATIC_FEATURES = ["num_of_prev_attempts", "studied_credits", "date_registration"]
FAIRNESS_GROUPS = ["gender", "age_band", "disability"]

# ---------- Model hyperparameters (small, CPU friendly) ----------
MLP_HIDDEN = [64, 32]
MLP_DROPOUT = 0.3
LSTM_HIDDEN = 32
LSTM_LAYERS = 1
LSTM_DROPOUT = 0.2
AE_HIDDEN = [16, 8]          # encoder sizes; 8 = bottleneck
AE_THRESHOLD_PERCENTILE = 95 # validation reconstruction error percentile
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 100
PATIENCE = 10                # early stopping

# ---------- Dashboard ----------
RISK_HIGH = 0.6
RISK_MEDIUM = 0.35
MC_DROPOUT_SAMPLES = 30      # forward passes used to estimate uncertainty
N_DEMO_STUDENTS = 12

# ---------- Topic quiz: free AI question generator (src/question_gen.py) ----------
# Keys are read from the environment or a .env file in the project folder - never stored in code.
# Providers are tried in this order; models can be changed here or with the env variables shown.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")        # free tier, open-weight; console.groq.com/docs/models
# tried next on Groq if the main model is busy (429) or retired (404)
# (each Groq model has its own free allowance: about 100 requests a day and 8,000 tokens a minute)
GROQ_BACKUP_MODELS = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openrouter/free")  # routes to a free model
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")            # offline fallback
QUIZ_TIMEOUT_SECONDS = 30
QUESTIONS_PER_TOPIC = 5      # generated per topic, and shown per quiz

# ---------- Lectures, notes and the study assistant (src/lectures.py) ----------
# Uploaded lecture files stay on this computer, next to the database: data/uploads/<user>/<subject>/
def uploads_dir():
    return Path(DB_PATH).parent / "uploads"


# Online, one AI key is shared by everyone, so each student gets a daily number of AI requests
AI_DAILY_LIMIT = int(os.environ.get("AI_DAILY_LIMIT", "25"))
UPLOAD_TYPES = ["pdf", "pptx", "docx", "png", "jpg", "jpeg"]
# Free-limit friendly sizes: one request must stay well under Groq's 8,000 tokens a minute
AI_CHUNK_CHARS = 12000       # lecture text per notes request (about 3,000 tokens)
AI_TOPICS_CHARS = 14000      # condensed lecture text sent once to suggest topics
AI_MAX_CHUNKS = 6            # longer lectures: later parts get offline notes
AI_QUIZ_CONTEXT_CHARS = 3000 # lecture text sent when creating questions for one topic
AI_CHAT_CONTEXT_CHARS = 6000 # lecture passages sent with one chatbot question
AI_WAIT_SECONDS = 30         # longest wait for the per-minute limit before giving up
# Groq vision model for photos of notes/slides (not every key has one; photos then keep "text not extracted")
GROQ_VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
