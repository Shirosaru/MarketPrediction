"""Model training helpers and lightweight wrappers."""
from typing import Any
import numpy as np

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

from sklearn.ensemble import RandomForestRegressor


class SimpleModel:
    """A thin wrapper that uses XGBoost if available, otherwise RandomForest."""
    def __init__(self, **kwargs: Any):
        if XGBRegressor is not None:
            self._model = XGBRegressor(n_estimators=200, tree_method='hist', **kwargs)
            self.backend = 'xgb'
        else:
            self._model = RandomForestRegressor(n_estimators=200, **kwargs)
            self.backend = 'rf'

    def fit(self, X, y):
        # Ensure X is numeric numpy array (drop object columns if present)
        try:
            import numpy as _np
            if hasattr(X, 'select_dtypes'):
                X_num = X.select_dtypes(include=[_np.number]).values
            else:
                X_num = _np.asarray(X)
        except Exception:
            X_num = X
        self._model.fit(X_num, y)

    def predict(self, X):
        try:
            import numpy as _np
            if hasattr(X, 'select_dtypes'):
                X_num = X.select_dtypes(include=[_np.number]).values
            else:
                X_num = _np.asarray(X)
        except Exception:
            X_num = X
        preds = self._model.predict(X_num)
        return np.asarray(preds)
