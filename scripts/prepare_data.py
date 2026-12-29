"""
Step 1 of the pipeline: load OULAD, validate, build features and splits.

Run:  python -m scripts.prepare_data
Output: data/processed/dataset.joblib and reports/data_report.json
"""
import json

import joblib

from src import config
from src.features import build_dataset


def main():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading and validating data...")
    table, weekly, items, report = build_dataset()

    joblib.dump({"table": table, "weekly": weekly, "items": items},
                config.PROCESSED_DIR / "dataset.joblib")

    summary = {
        "row_counts": report.row_counts,
        "issues": report.issues,
        "records": int(len(table)),
        "assessment_items": int(len(items)),
        "files_used": ["courses.csv", "assessments.csv", "studentInfo.csv",
                       "studentRegistration.csv", "studentAssessment.csv"],
        "source": "Open University Learning Analytics Dataset (OULAD), CC BY 4.0 - Kuzilek et al. (2017)",
        "split_sizes": table["split"].value_counts().to_dict(),
        "at_risk_rate_by_split": table.groupby("split")["at_risk"].mean().round(3).to_dict(),
        "records_with_future_score": int(table["future_score"].notna().sum()),
        "cutoff_weeks": config.CUTOFF_WEEKS,
        "test_presentation": config.TEST_PRESENTATION,
    }
    with open(config.REPORTS_DIR / "data_report.json", "w") as f:
        json.dump(summary, f, indent=2, default=int)

    print("\nValidation issues:")
    print(report.to_frame().to_string(index=False))
    print(f"\nRecords: {len(table):,}   splits: {summary['split_sizes']}")
    print(f"At-risk rate by split: {summary['at_risk_rate_by_split']}")
    print(f"Saved to {config.PROCESSED_DIR / 'dataset.joblib'}")


if __name__ == "__main__":
    main()
