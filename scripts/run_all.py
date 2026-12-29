"""
Run the whole pipeline in order:  prepare data -> train models -> build demo database.

    python -m scripts.run_all            # uses whatever CSVs are in data/raw/
    python -m scripts.run_all --sample   # first creates synthetic test data
"""
import argparse

from scripts import make_sample_data, prepare_data, seed_demo
from src import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="generate synthetic data first")
    if ap.parse_args().sample:
        make_sample_data.main()
    print("\n[1/3] Preparing data"), prepare_data.main()
    print("\n[2/3] Training models"), train.main()
    print("\n[3/3] Building demo database"), seed_demo.main(reset=True)
    print("\nAll done. Start the dashboard with:  python -m streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
