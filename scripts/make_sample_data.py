"""
Create a SMALL SYNTHETIC dataset with the same files and columns as the OULAD tables
NeuroLearn uses (courses, assessments, studentInfo, studentRegistration, studentAssessment).

Use it to test the whole pipeline before (or without) downloading the real OULAD.
The numbers are random, so results from this data mean nothing academically.
For the real project, download OULAD into data/raw/ instead (see README).

Run:  python -m scripts.make_sample_data
"""
import argparse

import numpy as np
import pandas as pd

from src import config

MODULES = ["AAA", "BBB", "CCC"]
PRESENTATIONS = ["2013B", "2013J", "2014B", "2014J"]
LENGTH = 240


def main(n_per_presentation=300, out_dir=config.RAW_DIR, seed=config.SEED):
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    courses, assessments, info, reg, sa = [], [], [], [], []
    next_assess = 1000
    student_pool = np.arange(100000, 100000 + n_per_presentation * 10)

    for mod in MODULES:
        for pres in PRESENTATIONS:
            courses.append((mod, pres, LENGTH))
            a_ids = []
            for kind, day, w in [("TMA", 20, 10), ("CMA", 30, 5), ("TMA", 50, 15),
                                 ("TMA", 90, 20), ("CMA", 100, 5), ("TMA", 130, 20),
                                 ("TMA", 170, 25), ("Exam", np.nan, 100)]:
                assessments.append((mod, pres, next_assess, kind, day, w))
                a_ids.append((next_assess, kind, day))
                next_assess += 1
            students = rng.choice(student_pool, n_per_presentation, replace=False)
            for sid in students:
                ability, engagement = rng.multivariate_normal([0, 0], [[1, .5], [.5, 1]])
                drop_rate = rng.uniform(-0.02, 0.01)  # some students slowly disengage
                withdraw = rng.random() < 1 / (1 + np.exp(1.2 + 1.3 * engagement))
                w_day = rng.integers(5, 200) if withdraw else np.nan
                reg_day = int(rng.integers(-120, 5))
                info.append(dict(code_module=mod, code_presentation=pres, id_student=sid,
                                 gender=rng.choice(["M", "F"]),
                                 region="Region " + str(rng.integers(1, 6)),
                                 highest_education=rng.choice(["A Level", "HE Qualification",
                                                               "Lower Than A Level"]),
                                 imd_band=rng.choice(["0-10%", "40-50%", "90-100%", np.nan]),
                                 age_band=rng.choice(["0-35", "35-55", "55<="], p=[.7, .27, .03]),
                                 num_of_prev_attempts=int(rng.choice([0, 0, 0, 1, 2])),
                                 studied_credits=int(rng.choice([30, 60, 90, 120])),
                                 disability=rng.choice(["N", "Y"], p=[.9, .1]),
                                 final_result=None))
                reg.append((mod, pres, sid, reg_day, w_day))

                # assessments
                scores = []
                for aid, kind, due in a_ids:
                    if kind == "Exam" or (withdraw and due >= w_day):
                        continue
                    # students who slowly disengage skip more work later in the course
                    if rng.random() > 1 / (1 + np.exp(-(1.5 + 1.2 * engagement + drop_rate * due))):
                        continue
                    sc = float(np.clip(rng.normal(62 + 14 * ability + 5 * engagement, 10), 0, 100))
                    sub = int(due + rng.integers(-6, 3) + (rng.integers(1, 10) if rng.random() < .1 else 0))
                    sa.append((aid, sid, sub, 0, round(sc)))
                    scores.append(sc)
                if withdraw:
                    res = "Withdrawn"
                else:
                    m = np.mean(scores) if scores else 0
                    m += rng.normal(0, 8)
                    res = "Fail" if m < 50 else "Distinction" if m > 82 else "Pass"
                info[-1]["final_result"] = res

    # a few deliberately invalid rows, to show that validation works (FR-01)
    sa.append((1000, int(student_pool[0]), 15, 0, 150))
    sa.append((1001, int(student_pool[1]), 25, 0, np.nan))

    def save(rows, cols, name):
        df = pd.DataFrame(rows, columns=cols) if not isinstance(rows[0], dict) else pd.DataFrame(rows)
        df.to_csv(out_dir / name, index=False, na_rep="?")
        print(f"  {name:<26} {len(df):>9,} rows")

    print(f"Writing synthetic OULAD-shaped data to {out_dir}")
    save(courses, ["code_module", "code_presentation", "module_presentation_length"], "courses.csv")
    save(assessments, ["code_module", "code_presentation", "id_assessment", "assessment_type",
                       "date", "weight"], "assessments.csv")
    save(info, None, "studentInfo.csv")
    save(reg, ["code_module", "code_presentation", "id_student", "date_registration",
               "date_unregistration"], "studentRegistration.csv")
    save(sa, ["id_assessment", "id_student", "date_submitted", "is_banked", "score"],
         "studentAssessment.csv")
    (out_dir / "SYNTHETIC_DATA.txt").write_text(
        "The CSV files in this folder were generated by scripts/make_sample_data.py.\n"
        "Delete this file (and the CSVs) when you switch to the real OULAD data.\n")
    print("Done. (Synthetic data - for testing only.)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", type=int, default=300,
                    help="students per course presentation")
    main(ap.parse_args().students)
