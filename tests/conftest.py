"""Shared fixtures for handedness_rotation package tests."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from rotation import RotationMatrix

from handedness_rotation import Axis, CoordinateHandedness, SingleHandedRotation


@pytest.fixture
def rotation_z_90_matrix() -> FloatArray:
    """
    Return a 90° counter-clockwise rotation about +Z.

    Returns
    -------
    FloatArray
        Rotation matrix mapping +X to +Y.
    """
    return np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


@pytest.fixture
def generic_rotation_matrix() -> FloatArray:
    """
    Return a rotation with a non-zero angle about every axis.

    Returns
    -------
    FloatArray
        Product Rx(0.3) @ Ry(-0.5) @ Rz(1.1).
    """
    right = CoordinateHandedness.RIGHT
    rotation_x = SingleHandedRotation.from_axis_angle(
        RotationMatrix, Axis.X, 0.3, right
    )
    rotation_y = SingleHandedRotation.from_axis_angle(
        RotationMatrix, Axis.Y, -0.5, right
    )
    rotation_z = SingleHandedRotation.from_axis_angle(
        RotationMatrix, Axis.Z, 1.1, right
    )
    return (rotation_x @ rotation_y @ rotation_z).rotation_matrix
