from mini_ballistic.matrices import *
from mini_ballistic import Vector, Rotation
import pytest
import numpy as np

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