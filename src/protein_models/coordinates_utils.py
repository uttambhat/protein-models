import numpy as np


def calculate_angles_from_coordinates(coordinates):
    """
    Calculate internal angles from an array of 3D coordinates.
    
    Parameters
    ----------
    coordinates : np.ndarray
        Array of shape (N, 3) containing the 3D coordinates of N atoms.
    
    Returns
    -------
    np.ndarray
        Array of length N-2 containing the internal angles between consecutive
        triplets of atoms.
    """
    coordinates = np.asarray(coordinates)
    
    if coordinates.shape[0] < 3:
        return np.array([])
    
    # Vectors from central atom to neighbors
    ba = coordinates[:-2] - coordinates[1:-1]
    bc = coordinates[2:] - coordinates[1:-1]
    
    # Calculate angles using dot product formula: cos(θ) = (ba·bc) / (|ba||bc|)
    cos_angles = np.sum(ba * bc, axis=1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1))
    
    # Return angles, clipping to avoid numerical errors with arccos
    return np.arccos(np.clip(cos_angles, -1.0, 1.0))
