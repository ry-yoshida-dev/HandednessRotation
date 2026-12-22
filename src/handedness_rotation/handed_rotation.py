from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
import numpy.typing as npt
from array_type import FloatArray
from cartesian_axis import Axis, CoordinateHandedness
from rotation import RotationRepresentation

from .handedness_mismatch_error import HandednessMismatchError


class HandedRotation[R: RotationRepresentation](ABC):
    """
    A rotation of the ``rotation`` package tagged with the handedness of its frame.

    The numeric values follow ``rotation``: matrices use the column-vector convention
    ``v_new = R @ v``, and the same matrix describes a positive rotation by the grip
    rule of the frame's own hand. The tag records which handedness the source and
    target frames share, so rotations of different handedness cannot be composed or
    compared by mistake. Changing the tag changes the numbers only through
    ``to_opposite_handedness``.
    """

    coordinate_handedness: CoordinateHandedness
    """Handedness shared by the frames before and after the rotation."""

    @property
    @abstractmethod
    def representation(self) -> R:
        """Return the wrapped rotation of the ``rotation`` package."""

    @abstractmethod
    def _with_representation(
        self, representation: R, coordinate_handedness: CoordinateHandedness
    ) -> Self:
        """Return a copy holding ``representation`` with ``coordinate_handedness``."""

    @property
    def is_right_handed(self) -> bool:
        """Return whether the frames are right-handed."""
        return self.coordinate_handedness.is_right_handed

    @property
    def is_left_handed(self) -> bool:
        """Return whether the frames are left-handed."""
        return self.coordinate_handedness.is_left_handed

    @property
    def rotation_matrix(self) -> FloatArray:
        """Return the rotation matrix with shape (3, 3), or (N, 3, 3) for a batch."""
        return self.representation.rotation_matrix

    @property
    def rotation_vector(self) -> FloatArray:
        """Return the rotation vector with shape (3,), or (N, 3) for a batch."""
        return self.representation.rotation_vector

    @property
    def wxyz(self) -> FloatArray:
        """Return scalar-first unit quaternions with shape (4,), or (N, 4) for a batch."""
        return self.representation.wxyz

    @property
    def xyzw(self) -> FloatArray:
        """Return scalar-last unit quaternions with shape (4,), or (N, 4) for a batch."""
        return self.representation.xyzw

    @property
    def inverse(self) -> Self:
        """Return the inverse rotation with the same handedness."""
        return self._with_representation(
            self.representation.inverse, self.coordinate_handedness
        )

    def __pow__(self, exponent: float) -> Self:
        """
        Return the rotation about the same axis by ``exponent`` times the angle.

        Parameters
        ----------
        exponent : float
            Multiplier of the rotation angle.
        """
        return self._with_representation(
            self.representation**exponent, self.coordinate_handedness
        )

    def apply(self, vectors: npt.ArrayLike) -> FloatArray:
        """
        Rotate vectors given in the same frame convention, computing ``R @ v``.

        Parameters
        ----------
        vectors : array_like
            One vector with shape (3,) or several with shape (M, 3). A batch of N
            rotations takes either one vector or N vectors, applied pairwise.

        Returns
        -------
        FloatArray
            Rotated vectors.

        Raises
        ------
        ValueError
            If ``vectors`` does not have shape (3,) or (M, 3), or does not pair with
            the batch.
        """
        return self.representation.apply(vectors)

    def extract_axis_rotation(self, axis: Axis) -> FloatArray:
        """
        Return the image of the unit vector of ``axis``, a column of the rotation matrix.

        Parameters
        ----------
        axis : Axis
            Axis whose rotated unit vector to return.

        Returns
        -------
        FloatArray
            The rotated axis with shape (3,), or (N, 3) for a batch.
        """
        return self.rotation_matrix[..., :, axis.to_index]

    def _require_same_handedness(self, other: CoordinateHandedness) -> None:
        if other is not self.coordinate_handedness:
            raise HandednessMismatchError(
                expected=self.coordinate_handedness, actual=other
            )

    def _opposite_handedness(self) -> CoordinateHandedness:
        match self.coordinate_handedness:
            case CoordinateHandedness.RIGHT:
                return CoordinateHandedness.LEFT
            case CoordinateHandedness.LEFT:
                return CoordinateHandedness.RIGHT

    def _opposite_handedness_corrections(self, flip_axis: Axis) -> FloatArray:
        """
        Return the rotations ``P`` with ``R @ P = D @ R @ D`` for the reflection ``D``.

        Composing with ``P`` instead of building ``D @ R @ D`` directly keeps the
        representation of the wrapped rotation, such as a quaternion's format.
        """
        reflection: FloatArray = np.eye(3, dtype=np.float64)
        reflection[flip_axis.to_index, flip_axis.to_index] = -1.0
        matrices: FloatArray = self.rotation_matrix
        return np.swapaxes(matrices, -1, -2) @ reflection @ matrices @ reflection
