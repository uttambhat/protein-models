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


def calculate_lengths_from_coordinates(coordinates):
    """
    Calculate bond lengths from an array of 3D coordinates.
    
    Parameters
    ----------
    coordinates : np.ndarray
        Array of shape (N, 3) containing the 3D coordinates of N atoms.
    
    Returns
    -------
    np.ndarray
        Array of length N-1 containing the distances between consecutive atoms.
    """
    coordinates = np.asarray(coordinates)
    return np.linalg.norm(np.diff(coordinates, axis=0), axis=1)


def calculate_3d_angles_from_coordinates(coordinates):
    """
    Calculate bond angles with 3D orientation for each consecutive trio of atoms.
    
    Parameters
    ----------
    coordinates : np.ndarray
        Array of shape (N, 3) containing the 3D coordinates of N atoms.
    
    Returns
    -------
    np.ndarray
        Array of shape (N-2, 3) where each row contains:
        - bond angle (radians)
        - azimuthal angle of BA vector (radians, 0 to 2π)
        - polar angle of BA vector from Z-axis (radians, 0 to π)
    """
    coordinates = np.asarray(coordinates)
    
    if coordinates.shape[0] < 3:
        return np.empty((0, 3))
    
    # Vectors from central atom to neighbors
    ba = coordinates[:-2] - coordinates[1:-1]
    bc = coordinates[2:] - coordinates[1:-1]
    
    # Bond angles
    cos_angles = np.sum(ba * bc, axis=1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1))
    bond_angles = np.arccos(np.clip(cos_angles, -1.0, 1.0))
    
    # Azimuthal angle of BA in XY plane: atan2(y, x)
    azimuth = np.arctan2(ba[:, 1], ba[:, 0])
    
    # Polar angle from Z-axis: acos(z / |ba|)
    norm_ba = np.linalg.norm(ba, axis=1)
    polar = np.arccos(np.clip(ba[:, 2] / norm_ba, -1.0, 1.0))
    
    return np.column_stack([bond_angles, azimuth, polar])
