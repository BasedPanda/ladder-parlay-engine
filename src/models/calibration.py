import numpy as np
try:
    from sklearn.isotonic import IsotonicRegression
except Exception:  # Optional dependency fallback
    IsotonicRegression = None  # type: ignore


class ProbCalibrator:
    def __init__(self):
        self.iso = None

    def fit(self, p_raw: np.ndarray, y_true: np.ndarray):
        if IsotonicRegression is None:
            raise ImportError("scikit-learn is required for calibration")
        self.iso = IsotonicRegression(out_of_bounds="clip")
        self.iso.fit(p_raw, y_true)
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        if self.iso is None:
            return p_raw
        return self.iso.transform(p_raw)
