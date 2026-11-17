"""Ensemble orchestration: train multiple models and combine predictions."""
from typing import List
import numpy as np

from .models import SimpleModel


class Ensemble:
    def __init__(self, n_members: int = 3):
        self.members: List[SimpleModel] = [SimpleModel() for _ in range(n_members)]
        self.weights = np.ones(n_members) / n_members

    def fit(self, X, y):
        for m in self.members:
            m.fit(X, y)

    def predict(self, X):
        preds = np.vstack([m.predict(X) for m in self.members])
        weighted = (preds.T * self.weights).sum(axis=1)
        return weighted
