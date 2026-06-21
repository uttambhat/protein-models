"""Starter utilities for simple protein structure prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class StructureFeatures:
	"""Small handcrafted feature set for toy structure prediction."""

	length: float
	hydrophobic_fraction: float
	aromatic_fraction: float
	charge_balance: float


def _to_feature_matrix(records: Iterable[StructureFeatures]) -> np.ndarray:
	"""Convert structure feature records into a numeric matrix.

	Parameters
	----------
	records : Iterable[StructureFeatures]
		Input feature records.

	Returns
	-------
	numpy.ndarray
		Array of shape (n_samples, 4) with floating-point features.
	"""
	rows = [
		[
			float(r.length),
			float(r.hydrophobic_fraction),
			float(r.aromatic_fraction),
			float(r.charge_balance),
		]
		for r in records
	]
	if not rows:
		raise ValueError("records must contain at least one example")
	return np.asarray(rows, dtype=float)


class StructureRegressor:
	"""Predicts a toy continuous structure score from basic features."""

	def __init__(self, random_state: int = 0) -> None:
		"""Initialize the structure regressor.

		Parameters
		----------
		random_state : int, default=0
			Random seed used by the underlying model.

		Returns
		-------
		None
			Constructs the model pipeline.
		"""
		# ponytail: tree model on handcrafted features is intentionally simple.
		# Ceiling: weak biological fidelity. Upgrade path: replace with learned
		# sequence embeddings and a sequence model.
		self._model = make_pipeline(
			StandardScaler(),
			RandomForestRegressor(
				n_estimators=200,
				random_state=random_state,
				min_samples_leaf=2,
			),
		)

	def fit(self, records: Iterable[StructureFeatures], targets: Iterable[float]) -> "StructureRegressor":
		"""Fit the regressor on handcrafted structure features.

		Parameters
		----------
		records : Iterable[StructureFeatures]
			Training feature records.
		targets : Iterable[float]
			Continuous target values, one per input record.

		Returns
		-------
		StructureRegressor
			The fitted estimator instance.
		"""
		x = _to_feature_matrix(records)
		y = np.asarray(list(targets), dtype=float)
		if y.size == 0:
			raise ValueError("targets must contain at least one example")
		if x.shape[0] != y.shape[0]:
			raise ValueError("records and targets must have the same length")
		self._model.fit(x, y)
		return self

	def predict(self, records: Iterable[StructureFeatures]) -> np.ndarray:
		"""Predict structure scores for input feature records.

		Parameters
		----------
		records : Iterable[StructureFeatures]
			Feature records to score.

		Returns
		-------
		numpy.ndarray
			Predicted continuous scores with shape (n_samples,).
		"""
		x = _to_feature_matrix(records)
		return self._model.predict(x)


def self_check() -> None:
	"""Run a minimal assertion-based sanity check for the module.

	Parameters
	----------
	None

	Returns
	-------
	None
		Raises ``AssertionError`` if model wiring regresses.
	"""

	train_records = [
		StructureFeatures(50, 0.30, 0.05, -0.2),
		StructureFeatures(75, 0.45, 0.08, -0.1),
		StructureFeatures(110, 0.55, 0.10, 0.0),
		StructureFeatures(140, 0.62, 0.12, 0.2),
		StructureFeatures(180, 0.70, 0.14, 0.3),
	]
	# Synthetic score with monotonic trend in length/hydrophobicity.
	targets = np.asarray([0.8, 1.2, 1.8, 2.3, 2.8], dtype=float)

	model = StructureRegressor(random_state=42).fit(train_records, targets)
	preds = model.predict(train_records)
	mae = float(np.mean(np.abs(preds - targets)))
	assert mae < 0.45, f"self_check failed: mae={mae:.3f}"


if __name__ == "__main__":
	self_check()
	print("structures.self_check passed")
