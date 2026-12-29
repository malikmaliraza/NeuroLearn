"""
Feature engineering for NeuroLearn AI.

Output of build_dataset():
  * items   : one row per assignment/quiz due before the cutoff (the "gradebook")
  * weekly  : numpy array (n_records, CUTOFF_WEEKS, n_weekly_features)  -> LSTM input
  * table   : DataFrame with one row per student-course record:
              ids, static features, demographics (fairness only), targets, split

The SAME function `tabular_from_weekly()` turns weekly records into the MLP /
Autoencoder feature vector, both during training and inside the dashboard.
That keeps training and live inference consistent.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src import config
from src.data_loader import KEY, ValidationReport, load_small_tables

K = config.CUTOFF_WEEKS
F = config.WEEKLY_FEATURES


# ---------------------------------------------------------------------------
# 1. Population: which student-course records we can predict for
# ---------------------------------------------------------------------------
def build_population(t, report):
    info = t["studentInfo"].merge(t["studentRegistration"], on=KEY, how="left")
    # Students who already withdrew before the cutoff are not predictable "in the future".
    early = info["date_unregistration"].notna() & (info["date_unregistration"] < config.CUTOFF_DAY)
    report.add("population", "withdrew before cutoff (excluded, no future to predict)", early.sum())
    info = info[~early].copy()
    info["date_registration"] = info["date_registration"].fillna(info["date_registration"].median())
    info["at_risk"] = info["final_result"].map(config.RISK_LABELS).astype(int)
    return info.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Weekly records (inputs) and future scores (LSTM target)
# ---------------------------------------------------------------------------
def _assessment_records(t):
    """Every submission of an assignment (TMA) or quiz (CMA), with its due date."""
    asm = t["assessments"]
    asm = asm[asm["assessment_type"].isin(["TMA", "CMA"])]
    sa = t["studentAssessment"].merge(
        asm[["id_assessment", "code_module", "code_presentation", "date", "assessment_type"]],
        on="id_assessment", how="inner")
    sa = sa[sa["is_banked"] == 0]
    sa["late"] = (sa["date_submitted"] > sa["date"]).astype(int)
    return sa


def _due_before_cutoff(t):
    """Assignments and quizzes whose due date falls inside the input window."""
    asm = t["assessments"]
    asm = asm[asm["assessment_type"].isin(["TMA", "CMA"]) & asm["date"].notna()
              & (asm["date"] < config.CUTOFF_DAY)].copy()
    asm["week"] = (asm["date"] // 7).clip(0, K - 1).astype(int)
    return asm


CHANNELS = {"TMA": "assignment", "CMA": "quiz"}


def build_items(pop, t, sa):
    """
    One row per (student-course record, assignment/quiz due before the cutoff):
      row, channel ('assignment' | 'quiz'), week (0-based, by DUE date), submitted, late, mark
    A submission only counts if it happened before the cutoff - that is all we would
    know at prediction time.
    """
    idx = pop[KEY].reset_index().rename(columns={"index": "row"})
    asm = _due_before_cutoff(t)
    items = asm[["code_module", "code_presentation", "id_assessment", "assessment_type", "week", "date"]] \
        .merge(idx, on=["code_module", "code_presentation"])
    subs = sa[sa["date_submitted"] < config.CUTOFF_DAY][["id_assessment", "id_student", "score", "late"]]
    items = items.merge(subs, on=["id_assessment", "id_student"], how="left")
    items["submitted"] = items["score"].notna().astype(int)
    items["late"] = items["late"].fillna(0).astype(int)
    items["channel"] = items["assessment_type"].map(CHANNELS)
    items = items.rename(columns={"score": "mark", "date": "due_day"})
    return items[["row", "id_assessment", "assessment_type", "channel", "week", "due_day",
                  "submitted", "late", "mark"]].sort_values(["row", "week"]).reset_index(drop=True)


def items_to_weekly(items, n_records):
    """
    Turn assessment items into the weekly array used by the models.
    Used for OULAD records during training AND for the app's gradebook, so both are identical.
    items needs: row, channel, week, submitted, late, mark (NaN = no marks yet)
    """
    weekly = np.zeros((n_records, K, len(F)), dtype=np.float32)
    if len(items) == 0:
        return weekly
    col = {c: i for i, c in enumerate(F)}
    it = items.copy()
    it["week"] = it["week"].astype(int).clip(0, K - 1)
    it["graded_mark"] = it["mark"].where(it["submitted"] == 1)
    g = it.groupby(["row", "week", "channel"]).agg(
        due=("submitted", "size"), sub=("submitted", "sum"),
        mark=("graded_mark", "mean"), late=("late", "sum")).reset_index()
    for channel, due_c, sub_c, mark_c in [("assignment", "assignments_due", "assignments_submitted", "assignment_marks"),
                                          ("quiz", "quizzes_due", "quizzes_attempted", "quiz_marks")]:
        m = g[g["channel"] == channel]
        r, w = m["row"].to_numpy(int), m["week"].to_numpy(int)
        weekly[r, w, col[due_c]] = m["due"].to_numpy()
        weekly[r, w, col[sub_c]] = m["sub"].to_numpy()
        weekly[r, w, col[mark_c]] = m["mark"].fillna(0).to_numpy()
        np.add.at(weekly, (r, w, np.full(len(r), col["late_submissions"])), m["late"].to_numpy())
    return weekly


def build_targets(pop, sa):
    past = sa[sa["date_submitted"] < config.CUTOFF_DAY]
    future = sa[sa["date_submitted"] >= config.CUTOFF_DAY]
    past_mean = past.groupby(KEY)["score"].mean().rename("past_score_mean")
    fut_mean = future.groupby(KEY)["score"].mean().rename("future_score")
    out = pop.merge(past_mean, on=KEY, how="left").merge(fut_mean, on=KEY, how="left")
    return out


# ---------------------------------------------------------------------------
# 3. Tabular features from weekly records (shared by training + dashboard)
# ---------------------------------------------------------------------------
TABULAR_FEATURES = [
    "total_due", "total_submitted", "submission_rate", "missed_submissions",
    "assignments_submitted", "quizzes_attempted",
    "assignment_avg", "quiz_avg", "overall_avg", "min_mark", "last_mark", "mark_trend",
    "late_submissions", "weeks_since_last_submission",
] + config.STATIC_FEATURES


def _wavg(marks, counts):
    tot = counts.sum(1)
    return np.divide((marks * counts).sum(1), tot, out=np.zeros_like(tot), where=tot > 0)


def tabular_from_weekly(weekly, static):
    """
    weekly : array (n, K, len(WEEKLY_FEATURES))
    static : DataFrame / dict-like with STATIC_FEATURES columns, n rows
    returns DataFrame (n, TABULAR_FEATURES)
    """
    weekly = np.asarray(weekly, dtype=np.float64)
    if weekly.ndim == 2:
        weekly = weekly[None]
    j = {c: i for i, c in enumerate(F)}
    a_due, a_sub, a_mark = (weekly[:, :, j[c]] for c in
                            ["assignments_due", "assignments_submitted", "assignment_marks"])
    q_due, q_att, q_mark = (weekly[:, :, j[c]] for c in
                            ["quizzes_due", "quizzes_attempted", "quiz_marks"])
    due, sub = a_due + q_due, a_sub + q_att
    total_due, total_sub = due.sum(1), sub.sum(1)

    # average mark per week (assignments and quizzes together), weighted by count
    week_mark = np.divide(a_mark * a_sub + q_mark * q_att, sub, out=np.zeros_like(sub), where=sub > 0)
    has = sub > 0
    n_weeks = weekly.shape[1]
    first_w = np.where(has.any(1), np.argmax(has, 1), 0)
    last_w = np.where(has.any(1), n_weeks - 1 - np.argmax(has[:, ::-1], 1), -1)
    rows = np.arange(len(weekly))
    last_mark = np.where(last_w >= 0, week_mark[rows, np.clip(last_w, 0, None)], 0.0)
    first_mark = week_mark[rows, first_w]
    mark_trend = np.where(has.sum(1) >= 2, last_mark - first_mark, 0.0)
    min_mark = np.where(has.any(1), np.where(has, week_mark, np.inf).min(1), 0.0)

    out = pd.DataFrame({
        "total_due": total_due,
        "total_submitted": total_sub,
        # nothing due yet = nothing missed, so the rate is 1
        "submission_rate": np.divide(total_sub, total_due, out=np.ones_like(total_due),
                                     where=total_due > 0).clip(0, 1),
        "missed_submissions": np.clip(total_due - total_sub, 0, None),
        "assignments_submitted": a_sub.sum(1),
        "quizzes_attempted": q_att.sum(1),
        "assignment_avg": _wavg(a_mark, a_sub),
        "quiz_avg": _wavg(q_mark, q_att),
        "overall_avg": _wavg(week_mark, sub),
        "min_mark": min_mark,
        "last_mark": last_mark,
        "mark_trend": mark_trend,
        "late_submissions": weekly[:, :, j["late_submissions"]].sum(1),
        "weeks_since_last_submission": n_weeks - 1 - last_w,
    })
    static = pd.DataFrame(static).reset_index(drop=True)
    for c in config.STATIC_FEATURES:
        out[c] = static[c].astype(float).to_numpy()
    return out[TABULAR_FEATURES]


# ---------------------------------------------------------------------------
# 4. Leakage-aware splits
# ---------------------------------------------------------------------------
def assign_splits(table, seed=config.SEED):
    """
    test  = the latest presentation (chronological hold-out)
    train / val = earlier presentations, split by STUDENT so no student is in both.
    Students that appear in the test presentation are removed from train/val.
    """
    split = np.full(len(table), "train", dtype=object)
    is_test = table["code_presentation"] == config.TEST_PRESENTATION
    if not is_test.any():
        raise ValueError(f"No records for TEST_PRESENTATION={config.TEST_PRESENTATION}")
    split[is_test] = "test"
    test_students = set(table.loc[is_test, "id_student"])
    overlap = (~is_test) & table["id_student"].isin(test_students)
    split[overlap] = "excluded"

    pool = np.where(split == "train")[0]
    gss = GroupShuffleSplit(n_splits=1, test_size=config.VAL_FRACTION, random_state=seed)
    _, val_idx = next(gss.split(pool, groups=table["id_student"].to_numpy()[pool]))
    split[pool[val_idx]] = "val"
    return split


def build_dataset(raw_dir=config.RAW_DIR):
    report = ValidationReport()
    t, report = load_small_tables(raw_dir, report)
    pop = build_population(t, report)
    sa = _assessment_records(t)
    items = build_items(pop, t, sa)
    weekly = items_to_weekly(items, len(pop))
    table = build_targets(pop, sa)
    table["split"] = assign_splits(table)
    keep = table["split"] != "excluded"
    report.add("splits", "records removed because the student is also in the test "
                         "presentation", (~keep).sum())
    keep_rows = np.where(keep.to_numpy())[0]
    remap = pd.Series(np.arange(len(keep_rows)), index=keep_rows)
    items = items[items["row"].isin(keep_rows)].copy()
    items["row"] = items["row"].map(remap).astype(int)
    table, weekly = table[keep].reset_index(drop=True), weekly[keep_rows]
    return table, weekly, items.reset_index(drop=True), report
