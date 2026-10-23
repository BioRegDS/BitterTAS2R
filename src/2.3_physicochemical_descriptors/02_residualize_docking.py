"""Train-only residualization of docking scores using physicochemical descriptors."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class DockingResidualizer:
    """Remove the linear physicochemical component of docking scores."""

    def __init__(self, alpha=10.0):
        self.alpha = alpha
        self.physchem_scaler = StandardScaler()
        self.docking_scaler = StandardScaler()
        self.model = Ridge(alpha=alpha)
        self.is_fitted = False

    def fit(self, X_physchem, X_docking):
        """Fit scalers and Ridge regression using training data only."""
        X_physchem = np.asarray(X_physchem, dtype=float)
        X_docking = np.asarray(X_docking, dtype=float)

        if X_physchem.ndim != 2 or X_physchem.shape[1] != 9:
            raise ValueError("X_physchem must have 9 columns.")

        if X_docking.ndim != 2 or X_docking.shape[1] != 25:
            raise ValueError("X_docking must have 25 columns.")

        if X_physchem.shape[0] != X_docking.shape[0]:
            raise ValueError("Training sample counts do not match.")

        if not np.isfinite(X_physchem).all() or not np.isfinite(X_docking).all():
            raise ValueError("Training features contain nonfinite values.")

        P = self.physchem_scaler.fit_transform(X_physchem)
        D = self.docking_scaler.fit_transform(X_docking)

        self.model.fit(P, D)
        self.is_fitted = True

        return self

    def transform(self, X_physchem, X_docking):
        """Calculate residual docking features without refitting."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() on training data before transform().")

        X_physchem = np.asarray(X_physchem, dtype=float)
        X_docking = np.asarray(X_docking, dtype=float)

        if X_physchem.ndim != 2 or X_physchem.shape[1] != 9:
            raise ValueError("X_physchem must have 9 columns.")

        if X_docking.ndim != 2 or X_docking.shape[1] != 25:
            raise ValueError("X_docking must have 25 columns.")

        if X_physchem.shape[0] != X_docking.shape[0]:
            raise ValueError("Sample counts do not match.")

        if not np.isfinite(X_physchem).all() or not np.isfinite(X_docking).all():
            raise ValueError("Features contain nonfinite values.")

        P = self.physchem_scaler.transform(X_physchem)
        D = self.docking_scaler.transform(X_docking)

        return D - self.model.predict(P)

    def fit_transform(self, X_physchem, X_docking):
        """Fit on training data and return training residuals."""
        return self.fit(X_physchem, X_docking).transform(
            X_physchem, X_docking
        )
