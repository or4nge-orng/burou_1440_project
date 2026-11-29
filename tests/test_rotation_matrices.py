from mini_ballistic.matrices import *
from mini_ballistic import Vector, Rotation
import pytest
import numpy as np

rng = np.random.default_rng(18078)

def test_identity_and_angles():
    assert is_rotation(np.eye(3))
    c, s = np.cos(0.7), np.sin(0.7)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    assert is_rotation(R)

def test_reflection():
    assert not is_rotation(np.diag([1,1,-1]))

def test_scale():
    assert not is_rotation(2*np.eye(3))

def test_wrong_size():
    assert not is_rotation(np.eye(4))

@pytest.mark.parametrize("axis, angle", [((1,2,3),1.3), ((0,0,1),4), ((-1,0.5,0),2.5)])
def test_from_rotation_class(axis, angle):
    R = Rotation.from_axis_angle(Vector(*axis),angle).to_matrix()
    assert is_rotation(R)

def test_axis_angle_matrix_valid():
    with pytest.raises(ValueError):
        axis_angle_from_matrix(np.eye(6))

def test_identity():
    n, a = axis_angle_from_matrix(np.eye(3))
    assert a == 0.

@pytest.mark.parametrize("axis, angle", [((0,0,1), np.pi / 2), ((1,2,3),1.3),((-1,0.5,0), 2.5),((0,1,0),3.0)])
def test_round_trip(axis, angle):
    n = np.array(axis,dtype=float) / np.linalg.norm(axis)
    R = Rotation.from_axis_angle(Vector(*axis), angle).to_matrix()
    n2, a2 = axis_angle_from_matrix(R)
    assert a2 == pytest.approx(angle, abs=1e-12)
    assert n2 == pytest.approx(n)
    assert R @ n2 == pytest.approx(n2)
