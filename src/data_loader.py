"""
Load and validate the OULAD CSV files (requirement FR-01).

OULAD uses "?" for missing values, so we tell pandas to treat "?" as NaN.
NeuroLearn uses only academic performance data, so the large click files
(studentVle.csv, vle.csv) are NOT needed and are never loaded.
"""
from dataclasses import dataclass, field

import pandas as pd

from src import config

REQUIRED_COLUMNS = {
    "courses.csv": ["code_module", "code_presentation", "module_presentation_length"],
    "assessments.csv": ["code_module", "code_presentation", "id_assessment",
                        "assessment_type", "date", "weight"],
    "studentInfo.csv": ["code_module", "code_presentation", "id_student", "gender",
                        "age_band", "disability", "num_of_prev_attempts",
                        "studied_credits", "final_result"],
    "studentRegistration.csv": ["code_module", "code_presentation", "id_student",
                                "date_registration", "date_unregistration"],
    "studentAssessment.csv": ["id_assessment", "id_student", "date_submitted",
                              "is_banked", "score"],
}

KEY = ["code_module", "code_presentation", "id_student"]


@dataclass
class ValidationReport:
    """Collects problems found while loading, so they can be shown to the user."""
    issues: list = field(default_factory=list)
    row_counts: dict = field(default_factory=dict)

    def add(self, file, message, n_rows=0):
        self.issues.append({"file": file, "issue": message, "rows": int(n_rows)})

    def to_frame(self):
        return pd.DataFrame(self.issues, columns=["file", "issue", "rows"])


def _read(name, raw_dir, **kwargs):
    path = raw_dir / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download OULAD and put its CSV files in {raw_dir}")
    return pd.read_csv(path, na_values=["?", ""], **kwargs)


def _check_columns(df, name, report):
    missing = [c for c in REQUIRED_COLUMNS[name] if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    report.row_counts[name] = len(df)


def load_small_tables(raw_dir=config.RAW_DIR, report=None):
    """Load the five tables we use, validate them, and drop invalid rows."""
    report = report or ValidationReport()
    t = {}
    for name in ["courses.csv", "assessments.csv", "studentInfo.csv",
                 "studentRegistration.csv", "studentAssessment.csv"]:
        df = _read(name, raw_dir)
        _check_columns(df, name, report)
        t[name.replace(".csv", "")] = df

    info = t["studentInfo"]
    bad = ~info["final_result"].isin(config.RISK_LABELS)
    if bad.any():
        report.add("studentInfo.csv", "unknown final_result value (row dropped)", bad.sum())
        t["studentInfo"] = info[~bad]
    dup = t["studentInfo"].duplicated(KEY)
    if dup.any():
        report.add("studentInfo.csv", "duplicate student-course rows (kept first)", dup.sum())
        t["studentInfo"] = t["studentInfo"][~dup]

    sa = t["studentAssessment"]
    bad = sa["score"].notna() & ~sa["score"].between(0, 100)
    if bad.any():
        report.add("studentAssessment.csv", "score outside 0-100 (row dropped)", bad.sum())
    miss = sa["score"].isna()
    if miss.any():
        report.add("studentAssessment.csv", "missing score (row dropped)", miss.sum())
    t["studentAssessment"] = sa[~bad & ~miss]

    asm = t["assessments"]
    if asm["date"].isna().any():
        # In OULAD, final exams often have no date; we do not use exams as inputs.
        report.add("assessments.csv", "missing due date (mostly final exams; ignored)",
                   asm["date"].isna().sum())
    return t, report
