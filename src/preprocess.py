"""
Scaling for model inputs. Fitted on the TRAINING split only, then reused everywhere.
Skewed count features are log-transformed first; marks are divided by 100.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import TABULAR_FEATURES

LOG_TABULAR = ["late_submissions", "missed_submissions"]
LOG_WEEKLY = ["late_submissions"]
MARK_WEEKLY = ["assignment_marks", "quiz_marks"]   # percentages, divided by 100


class TabularPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.log_idx = [TABULAR_FEATURES.index(c) for c in LOG_TABULAR]

    def _transform_raw(self, df):
        x = df[TABULAR_FEATURES].to_numpy(dtype=np.float64).copy()
        x[:, self.log_idx] = np.log1p(np.clip(x[:, self.log_idx], 0, None))
        return x

    def fit(self, df):
        self.scaler.fit(self._transform_raw(df))
        return self

    def transform(self, df):
        return self.scaler.transform(self._transform_raw(df)).astype(np.float32)


class WeeklyPreprocessor:
    def __init__(self):
        self.mean = self.std = None
        self.log_idx = [config.WEEKLY_FEATURES.index(c) for c in LOG_WEEKLY]
        self.mark_idx = [config.WEEKLY_FEATURES.index(c) for c in MARK_WEEKLY]

    def _raw(self, weekly):
        w = np.asarray(weekly, dtype=np.float64).copy()
        if w.ndim == 2:
            w = w[None]
        w[:, :, self.log_idx] = np.log1p(np.clip(w[:, :, self.log_idx], 0, None))
        w[:, :, self.mark_idx] /= 100.0
        return w

    def fit(self, weekly):
        w = self._raw(weekly).reshape(-1, len(config.WEEKLY_FEATURES))
        self.mean, self.std = w.mean(0), w.std(0) + 1e-6
        return self

    def transform(self, weekly):
        return ((self._raw(weekly) - self.mean) / self.std).astype(np.float32)
