import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from protein_models.coordinates_utils import (
    calculate_angles_from_coordinates,
    calculate_lengths_from_coordinates,
    calculate_3d_angles_from_coordinates,
)


def test_n3_zero_degrees():
    """Three atoms with vectors pointing the same direction should give angle ≈ 0°."""
    # B at origin, A and C on same ray from B
    coords = np.array([[1, 0, 0], [0, 0, 0], [2, 0, 0]], dtype=float)
    angles = calculate_angles_from_coordinates(coords)
    assert len(angles) == 1
    assert np.isclose(angles[0], 0, atol=1e-10), f"Expected 0°, got {np.degrees(angles[0])}°"


def test_n3_ninety_degrees():
    """Three atoms forming a right angle should give angle ≈ 90°."""
    # B at origin, A on x-axis, C on y-axis
    coords = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0]], dtype=float)
    angles = calculate_angles_from_coordinates(coords)
    assert len(angles) == 1
    expected = np.pi / 2  # 90 degrees in radians
    assert np.isclose(angles[0], expected, atol=1e-10), f"Expected 90°, got {np.degrees(angles[0])}°"


def test_n3_one_eighty_degrees():
    """Three collinear atoms with B between A and C should give angle ≈ 180°."""
    # A and C on opposite sides of B
    coords = np.array([[1, 0, 0], [0, 0, 0], [-1, 0, 0]], dtype=float)
    angles = calculate_angles_from_coordinates(coords)
    assert len(angles) == 1
    expected = np.pi  # 180 degrees in radians
    assert np.isclose(angles[0], expected, atol=1e-10), f"Expected 180°, got {np.degrees(angles[0])}°"


def test_edge_case_empty():
    """Fewer than 3 atoms should return empty array."""
    coords = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
    angles = calculate_angles_from_coordinates(coords)
    assert len(angles) == 0


def test_lengths_basic():
    """Three atoms should give 2 bond lengths."""
    coords = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=float)
    lengths = calculate_lengths_from_coordinates(coords)
    assert len(lengths) == 2
    assert np.isclose(lengths[0], 1.0)  # Distance from (0,0,0) to (1,0,0)
    assert np.isclose(lengths[1], 1.0)  # Distance from (1,0,0) to (1,1,0)


def test_3d_angles_shape():
    """N atoms should give (N-2, 3) output."""
    coords = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=float)
    angles_3d = calculate_3d_angles_from_coordinates(coords)
    assert angles_3d.shape == (2, 3)  # 4 atoms -> 2 rows of 3 angles each


def test_3d_angles_bond_angle():
    """First column should match bond angles."""
    coords = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0]], dtype=float)
    angles_3d = calculate_3d_angles_from_coordinates(coords)
    bond_angle_expected = np.pi / 2  # 90 degrees
    assert np.isclose(angles_3d[0, 0], bond_angle_expected, atol=1e-10)


if __name__ == "__main__":
    test_n3_zero_degrees()
    test_n3_ninety_degrees()
    test_n3_one_eighty_degrees()
    test_edge_case_empty()
    print("✓ All tests passed")
