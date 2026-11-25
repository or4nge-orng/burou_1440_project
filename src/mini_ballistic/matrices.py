import numpy as np

def is_rotation(R: np.ndarray, tol: float = 1e-9) -> bool:
    R = np.array(R, dtype=float)

    if R.shape != (3,3):
        return False

    return bool(np.allclose(R.T @ R, np.eye(3), atol=tol) and abs(np.linalg.det(R) - 1) < tol)
