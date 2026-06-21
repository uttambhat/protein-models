"""Starter utilities for simple protein-protein interaction prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class PairFeatures:
	"""Compact features describing two proteins as one pair."""

	protein_a_length: float
	protein_b_length: float
	hydropathy_delta: float
	motif_overlap: float


def _to_feature_matrix(records: Iterable[PairFeatures]) -> np.ndarray:
	rows = [
		[
			float(r.protein_a_length),
			float(r.protein_b_length),
			float(r.hydropathy_delta),
			float(r.motif_overlap),
		]
		for r in records
	]
	if not rows:
		raise ValueError("records must contain at least one example")
	return np.asarray(rows, dtype=float)


class InteractionClassifier:
	"""Predicts if two proteins interact (0 or 1)."""

	def __init__(self, random_state: int = 0) -> None:
		# ponytail: linear classifier keeps this baseline debuggable.
		# Ceiling: cannot model complex nonlinear sequence interactions.
		# Upgrade path: nonlinear model on learned sequence representations.
		self._model = make_pipeline(
			StandardScaler(),
			LogisticRegression(max_iter=500, random_state=random_state),
		)

	def fit(self, records: Iterable[PairFeatures], labels: Iterable[int]) -> "InteractionClassifier":
		x = _to_feature_matrix(records)
		y = np.asarray(list(labels), dtype=int)
		if y.size == 0:
			raise ValueError("labels must contain at least one example")
		if x.shape[0] != y.shape[0]:
			raise ValueError("records and labels must have the same length")
		unique = set(np.unique(y).tolist())
		if not unique.issubset({0, 1}):
			raise ValueError("labels must be binary values in {0, 1}")
		self._model.fit(x, y)
		return self

	def predict(self, records: Iterable[PairFeatures]) -> np.ndarray:
		x = _to_feature_matrix(records)
		return self._model.predict(x)

	def predict_proba(self, records: Iterable[PairFeatures]) -> np.ndarray:
		x = _to_feature_matrix(records)
		return self._model.predict_proba(x)[:, 1]


def self_check() -> None:
	"""Minimal runnable check for classifier training and inference."""

	train_records = [
		PairFeatures(80, 85, 0.05, 0.70),
		PairFeatures(110, 95, 0.02, 0.65),
		PairFeatures(220, 140, 0.50, 0.10),
		PairFeatures(170, 60, 0.40, 0.20),
		PairFeatures(105, 115, 0.01, 0.75),
		PairFeatures(210, 220, 0.55, 0.05),
	]
	labels = np.asarray([1, 1, 0, 0, 1, 0], dtype=int)

	model = InteractionClassifier(random_state=42).fit(train_records, labels)
	preds = model.predict(train_records)
	acc = float(np.mean(preds == labels))
	assert acc >= 0.83, f"self_check failed: acc={acc:.2f}"


if __name__ == "__main__":
	self_check()
	print("interactions.self_check passed")
