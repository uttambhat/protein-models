"""Simple physics-informed losses for protein structure modeling."""

from __future__ import annotations

import numpy as np


def _as_coords(coords: np.ndarray) -> np.ndarray:
	"""Validate and normalize residue coordinates.

	Parameters
	----------
	coords : numpy.ndarray
		Input coordinates expected to represent 3D residue positions.

	Returns
	-------
	numpy.ndarray
		Floating-point array of shape (n_residues, 3).
	"""
	arr = np.asarray(coords, dtype=float)
	if arr.ndim != 2 or arr.shape[1] != 3:
		raise ValueError("coords must have shape (n_residues, 3)")
	if arr.shape[0] < 2:
		raise ValueError("coords must contain at least 2 residues")
	return arr


def residue_distance_penalty(coords: np.ndarray, min_distance: float = 2.5) -> float:
	"""Penalize residue pairs that are unrealistically close in 3D.

	Parameters
	----------
	coords : numpy.ndarray
		Residue coordinates with shape (n_residues, 3).
	min_distance : float, default=2.5
		Minimum acceptable pairwise distance.

	Returns
	-------
	float
		Mean squared hinge penalty over all unordered residue pairs.
	"""

	xyz = _as_coords(coords)
	if min_distance <= 0:
		raise ValueError("min_distance must be positive")

	# ponytail: O(n^2) all-pairs check is the shortest robust baseline.
	# Ceiling: quadratic cost for long proteins. Upgrade path: KD-tree neighbor search.
	diffs = xyz[:, None, :] - xyz[None, :, :]
	dists = np.linalg.norm(diffs, axis=-1)
	upper_mask = np.triu(np.ones_like(dists, dtype=bool), k=1)
	pair_dists = dists[upper_mask]
	violations = np.maximum(0.0, min_distance - pair_dists)
	return float(np.mean(violations * violations))


def bond_angle_penalty(coords: np.ndarray, min_angle_deg: float = 70.0) -> float:
	"""Penalize backbone bend angles that are too small across triplets.

	Parameters
	----------
	coords : numpy.ndarray
		Residue coordinates with shape (n_residues, 3).
	min_angle_deg : float, default=70.0
		Minimum acceptable angle in degrees for each consecutive triplet.

	Returns
	-------
	float
		Mean squared hinge penalty across consecutive triplet angles.
	"""

	xyz = _as_coords(coords)
	if xyz.shape[0] < 3:
		raise ValueError("coords must contain at least 3 residues for angle penalties")
	if not (0.0 < min_angle_deg < 180.0):
		raise ValueError("min_angle_deg must be in (0, 180)")

	v1 = xyz[1:-1] - xyz[:-2]
	v2 = xyz[2:] - xyz[1:-1]
	v1_norm = np.linalg.norm(v1, axis=1)
	v2_norm = np.linalg.norm(v2, axis=1)
	if np.any(v1_norm == 0.0) or np.any(v2_norm == 0.0):
		raise ValueError("consecutive residues must not overlap")

	dot = np.sum(v1 * v2, axis=1)
	cos_theta = dot / (v1_norm * v2_norm)
	cos_theta = np.clip(cos_theta, -1.0, 1.0)
	angles_deg = np.degrees(np.arccos(cos_theta))
	violations = np.maximum(0.0, min_angle_deg - angles_deg)
	return float(np.mean(violations * violations))


def physics_informed_loss(
	coords: np.ndarray,
	min_distance: float = 2.5,
	min_angle_deg: float = 70.0,
	distance_weight: float = 1.0,
	angle_weight: float = 1.0,
) -> float:
	"""Compute a weighted sum of simple geometry penalties.

	Parameters
	----------
	coords : numpy.ndarray
		Residue coordinates with shape (n_residues, 3).
	min_distance : float, default=2.5
		Minimum acceptable residue-residue distance.
	min_angle_deg : float, default=70.0
		Minimum acceptable angle in degrees for consecutive triplets.
	distance_weight : float, default=1.0
		Weight applied to the distance penalty.
	angle_weight : float, default=1.0
		Weight applied to the angle penalty.

	Returns
	-------
	float
		Combined weighted physics-informed loss value.
	"""

	if distance_weight < 0.0 or angle_weight < 0.0:
		raise ValueError("distance_weight and angle_weight must be non-negative")
	return (
		distance_weight * residue_distance_penalty(coords, min_distance=min_distance)
		+ angle_weight * bond_angle_penalty(coords, min_angle_deg=min_angle_deg)
	)


def self_check() -> None:
	"""Run a minimal assertion-based sanity check for loss behavior.

	Parameters
	----------
	None

	Returns
	-------
	None
		Raises ``AssertionError`` if clashing geometry is not penalized more.
	"""

	bad = np.array(
		[
			[0.0, 0.0, 0.0],
			[0.4, 0.0, 0.0],
			[0.6, 0.0, 0.0],
			[0.8, 0.1, 0.0],
		],
		dtype=float,
	)
	good = np.array(
		[
			[0.0, 0.0, 0.0],
			[3.0, 0.0, 0.0],
			[3.0, 3.0, 0.0],
			[6.0, 3.0, 0.0],
		],
		dtype=float,
	)

	bad_loss = physics_informed_loss(bad)
	good_loss = physics_informed_loss(good)
	assert bad_loss > good_loss, (
		f"self_check failed: expected bad_loss ({bad_loss:.4f}) > good_loss ({good_loss:.4f})"
	)


if __name__ == "__main__":
	self_check()
	print("utilities.self_check passed")
