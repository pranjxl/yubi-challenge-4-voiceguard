"""Layer 2: semantic classifier for meaning-level violations.

Character n-grams (3-5, word-boundary aware) + word uni/bi-grams feeding a class-balanced
logistic regression. Chosen over a transformer because:
  * ~0.05 ms/utterance on CPU, so 100k calls/day is a rounding error;
  * char n-grams are robust to ASR misspellings and Hinglish transliteration;
  * calibrated-ish probabilities let us route an *uncertainty band* to review
    instead of forcing a binary decision;
  * fits in a 3-minute container build with no GPU and no model download.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .normalize import normalize


def _pipeline(seed: int) -> Pipeline:
    feats = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
    ])
    clf = LogisticRegression(C=4.0, class_weight=None, max_iter=3000, random_state=seed)
    return Pipeline([("feats", feats), ("clf", clf)])


@dataclass
class Prediction:
    label: str
    prob: float          # probability of `label`
    p_violation: float   # 1 - P(NONE): mass on any violating class


class SemanticModel:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.agent = _pipeline(seed)
        self.customer = _pipeline(seed)
        self.fitted = False

    def fit(self, agent_samples: list[tuple[str, str]], customer_samples: list[tuple[str, str]]) -> "SemanticModel":
        for model, samples in ((self.agent, agent_samples), (self.customer, customer_samples)):
            texts = [normalize(t) for t, _ in samples]
            labels = [lab for _, lab in samples]
            model.fit(texts, labels)
        self.fitted = True
        return self

    @staticmethod
    def _predict(model: Pipeline, normalised_texts: list[str]) -> list[Prediction]:
        if not normalised_texts:
            return []
        proba = model.predict_proba(normalised_texts)
        classes = list(model.classes_)
        none_idx = classes.index("NONE")
        out = []
        for row in proba:
            # Argmax over violating classes only: the band logic below decides PASS/REVIEW/FAIL.
            viol = [(p, c) for p, c in zip(row, classes) if c != "NONE"]
            p_best, c_best = max(viol)
            out.append(Prediction(c_best, float(p_best), float(1.0 - row[none_idx])))
        return out

    def predict_agent(self, normalised_texts: list[str]) -> list[Prediction]:
        return self._predict(self.agent, normalised_texts)

    def predict_customer(self, normalised_texts: list[str]) -> list[Prediction]:
        return self._predict(self.customer, normalised_texts)

    def classes(self) -> dict[str, list[str]]:
        return {"agent": list(self.agent.classes_), "customer": list(self.customer.classes_)}


def predictions_to_array(preds: list[Prediction]) -> np.ndarray:
    return np.array([p.p_violation for p in preds])
