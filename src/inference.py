"""
Live inference (requirement FR-03): load the saved models once and run them on a
student's weekly records. No retraining happens here.

Uncertainty: we use Monte-Carlo dropout - the model is run many times with dropout
switched ON, and the spread (standard deviation) of the answers shows how sure it is.
"""
import threading

import joblib
import numpy as np
import pandas as pd
import torch

from src import config
from src.features import TABULAR_FEATURES, tabular_from_weekly
from src.models import build

FRIENDLY = {
    "total_due": "assignments + quizzes due so far", "total_submitted": "assignments + quizzes submitted",
    "submission_rate": "share of due work submitted", "missed_submissions": "missed assignments/quizzes",
    "assignments_submitted": "assignments submitted", "quizzes_attempted": "quizzes attempted",
    "assignment_avg": "average assignment marks (%)", "quiz_avg": "average quiz marks (%)",
    "overall_avg": "overall average marks (%)", "min_mark": "lowest marks (%)",
    "last_mark": "most recent marks (%)", "mark_trend": "change from first to latest marks",
    "late_submissions": "late submissions", "weeks_since_last_submission": "weeks since last submission",
    "num_of_prev_attempts": "previous attempts at the course", "studied_credits": "credits being studied",
    "date_registration": "registration day (relative to course start)",
}


class ModelsNotTrained(Exception):
    pass


class NeuroLearnModels:
    def __init__(self, models_dir=config.MODELS_DIR):
        files = ["mlp.pt", "lstm.pt", "autoencoder.pt", "preprocessors.joblib"]
        missing = [f for f in files if not (models_dir / f).exists()]
        if missing:
            raise ModelsNotTrained(f"Missing {missing}. Run: python -m scripts.train_models")
        self.lock = threading.RLock()  # dropout is switched on and off, so one prediction at a time
        self.models = {}
        for name, file in [("mlp", "mlp.pt"), ("lstm", "lstm.pt"), ("autoencoder", "autoencoder.pt")]:
            ck = torch.load(models_dir / file, weights_only=False)
            m = build(name, ck["dims"])
            m.load_state_dict(ck["state_dict"])
            m.eval()
            self.models[name] = m
            if name == "autoencoder":
                self.threshold = ck["threshold"]
        pp = joblib.load(models_dir / "preprocessors.joblib")
        self.tab_pp, self.wk_pp = pp["tabular"], pp["weekly"]
        # typical (training-average) values, used in explanations and charts
        self.feature_means = pp["raw_feature_means"]
        self.weekly_typical = pp["weekly_typical"]
        self.weekly_typical_marks = pp.get("weekly_typical_marks")

    @staticmethod
    def _mc(model, x, n):
        model.train()          # dropout ON
        with torch.no_grad():
            outs = torch.stack([model(x) for _ in range(n)])
        model.eval()
        return outs

    def predict(self, *args, **kwargs):
        with self.lock:
            return self._predict(*args, **kwargs)

    def _predict(self, weekly, static, n_samples=config.MC_DROPOUT_SAMPLES):
        """
        weekly : array (CUTOFF_WEEKS, n_weekly_features) or DataFrame with WEEKLY_FEATURES
        static : dict with STATIC_FEATURES
        """
        if isinstance(weekly, pd.DataFrame):
            weekly = weekly[config.WEEKLY_FEATURES].to_numpy()
        weekly = np.asarray(weekly, dtype=np.float32)[None]
        tab = tabular_from_weekly(weekly, pd.DataFrame([static]))
        x = torch.tensor(self.tab_pp.transform(tab))
        w = torch.tensor(self.wk_pp.transform(weekly))
        torch.manual_seed(config.SEED)

        with torch.no_grad():
            risk = torch.sigmoid(self.models["mlp"](x)).item()
            future = float(np.clip(self.models["lstm"](w).item() * 100, 0, 100))
        risk_s = torch.sigmoid(self._mc(self.models["mlp"], x, n_samples)).squeeze().numpy()
        fut_s = np.clip(self._mc(self.models["lstm"], w, n_samples).squeeze().numpy() * 100, 0, 100)

        ae = self.models["autoencoder"]
        with torch.no_grad():
            per_feat = ((ae(x) - x) ** 2).squeeze().numpy()
        err = float(per_feat.mean())
        z = x.squeeze().numpy()
        top = np.argsort(per_feat)[::-1][:3]
        unusual = [{"feature": TABULAR_FEATURES[i], "label": FRIENDLY[TABULAR_FEATURES[i]],
                    "value": float(tab.iloc[0, i]),
                    "direction": "higher" if z[i] > 0 else "lower",
                    "share_of_error": float(per_feat[i] / per_feat.sum())} for i in top]

        level = ("High" if risk >= config.RISK_HIGH else
                 "Medium" if risk >= config.RISK_MEDIUM else "Low")
        return {
            "risk_prob": risk, "risk_std": float(risk_s.std()),
            "risk_interval": (float(np.percentile(risk_s, 10)), float(np.percentile(risk_s, 90))),
            "risk_level": level,
            # the same MLP output, shown to students as a chance of passing
            "pass_prob": 1 - risk,
            "pass_interval": (1 - float(np.percentile(risk_s, 90)), 1 - float(np.percentile(risk_s, 10))),
            "future_score": future, "future_std": float(fut_s.std()),
            "future_interval": (float(np.percentile(fut_s, 10)), float(np.percentile(fut_s, 90))),
            "recon_error": err, "threshold": self.threshold, "flagged": err > self.threshold,
            "unusual_features": unusual,
            "features": tab.iloc[0].to_dict(),
        }

    def risk_only(self, tab):
        x = torch.tensor(self.tab_pp.transform(tab))
        with torch.no_grad():
            return torch.sigmoid(self.models["mlp"](x)).numpy()

    def explain(self, features):
        with self.lock:
            return self._explain(features)

    def _explain(self, features):
        """
        Which inputs push THIS student's risk up or down?
        Occlusion method: replace one feature at a time with the typical (training-average)
        value and measure how much the MLP risk changes. Simple, model-agnostic and honest.
        """
        base = pd.DataFrame([features])[TABULAR_FEATURES]
        rows = [base]
        for f in TABULAR_FEATURES:
            alt = base.copy()
            alt[f] = self.feature_means[f]
            rows.append(alt)
        risks = self.risk_only(pd.concat(rows, ignore_index=True))
        out = [{"feature": f, "label": FRIENDLY[f], "value": float(base[f].iloc[0]),
                "typical": float(self.feature_means[f]), "effect": float(risks[0] - risks[i + 1])}
               for i, f in enumerate(TABULAR_FEATURES)]
        return sorted(out, key=lambda d: -abs(d["effect"]))

    def predict_many(self, weekly_batch, static_df):
        with self.lock:
            return self._predict_many(weekly_batch, static_df)

    def _predict_many(self, weekly_batch, static_df):
        """Fast batch prediction (no uncertainty), used by the instructor view."""
        tab = tabular_from_weekly(weekly_batch, static_df)
        x = torch.tensor(self.tab_pp.transform(tab))
        w = torch.tensor(self.wk_pp.transform(weekly_batch))
        with torch.no_grad():
            risk = torch.sigmoid(self.models["mlp"](x)).numpy()
            fut = np.clip(self.models["lstm"](w).numpy() * 100, 0, 100)
            err = self.models["autoencoder"].reconstruction_error(x).numpy()
        return pd.DataFrame({"risk_prob": risk, "future_score": fut, "recon_error": err,
                             "flagged": err > self.threshold})
