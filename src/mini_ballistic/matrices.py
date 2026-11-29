import numpy as np

def is_rotation(R: np.ndarray, tol: float = 1e-9) -> bool:
    R = np.array(R, dtype=float)

    if R.shape != (3,3):
        return False

    return bool(np.allclose(R.T @ R, np.eye(3), atol=tol) and abs(np.linalg.det(R) - 1) < tol)

def axis_angle_from_matrix(R: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, float]:
    R = np.array(R, dtype=float)

    if not is_rotation(R): 
        raise ValueError("Input must be a rotation matrix")

    skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    sin_part = np.linalg.norm(skew) / 2
    cos_part = (np.trace(R) - 1) / 2
    angle = float(np.arctan2(sin_part, cos_part))

    if angle < tol:
        return np.array([0., 0., 1.]), 0.

    _, _, Vt = np.linalg.svd(R - np.eye(3))
    axis = Vt[-1]
    axis = axis / np.linalg.norm(axis)
    axis *= -1 if np.dot(axis, skew) < 0 else 1

    return axis, angle
