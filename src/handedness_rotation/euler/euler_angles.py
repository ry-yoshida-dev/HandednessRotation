from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import FloatArray
from scipy.spatial.transform import Rotation
from units import Angle, AngleUnit

from ..order import ExtrinsicRotationOrder, IntrinsicRotationOrder


@dataclass
class EulerAngles:
    """
    Container for a length-3 Euler angle triple and its rotation convention.

    Parameters
    ----------
    value : FloatArray
        Shape (3,). ``value[i]`` is the angle about the i-th axis named in ``order``
        (same layout as ``scipy.spatial.transform.Rotation.as_euler``).
    order : IntrinsicRotationOrder or ExtrinsicRotationOrder
        Axis sequence for the angles in ``value``.
    unit : AngleUnit
        Angular unit of ``value``.

    Raises
    ------
    ValueError
        If ``value`` does not have shape (3,).

    Notes
    -----
    The ``roll``, ``pitch``, and ``yaw`` properties read ``value[0]``, ``value[1]``,
    and ``value[2]``. Those names match body roll, pitch, and yaw only when ``value``
    is stored that way (see ``EulerIndexMapper``).
    """

    value: FloatArray
    order: IntrinsicRotationOrder | ExtrinsicRotationOrder
    unit: AngleUnit

    def __post_init__(self) -> None:
        """Validate the shape of the angles."""
        if self.value.shape != (3,):
            raise ValueError(
                f"Euler angles must have shape (3,), got shape {self.value.shape}"
            )

    @property
    def rotation_matrix(self) -> FloatArray:
        """
        Compose the 3×3 rotation from ``value`` and ``order``.

        Intrinsic orders multiply each step on the right and extrinsic orders on the
        left, as in SciPy.

        Returns
        -------
        FloatArray
            Composed rotation matrix with shape (3, 3).
        """
        radians = np.asarray(
            Angle(value=self.value, unit=self.unit).radian, dtype=np.float64
        )
        return np.asarray(
            Rotation.from_euler(self.order.value, radians).as_matrix(),
            dtype=np.float64,
        )

    @property
    def is_degrees(self) -> bool:
        """Return whether the angles are in degrees."""
        return self.unit == AngleUnit.DEGREE

    @property
    def roll(self) -> Angle:
        """Return ``value[0]`` as a length-1 Angle (roll only when stored as roll)."""
        return Angle(value=self.value[0:1], unit=self.unit)

    @property
    def pitch(self) -> Angle:
        """Return ``value[1]`` as a length-1 Angle (pitch only when stored as pitch)."""
        return Angle(value=self.value[1:2], unit=self.unit)

    @property
    def yaw(self) -> Angle:
        """Return ``value[2]`` as a length-1 Angle (yaw only when stored as yaw)."""
        return Angle(value=self.value[2:3], unit=self.unit)

    @override
    def __str__(self) -> str:
        """Return a readable summary of the angles and their convention."""
        return f"EulerAngles(value={self.value}, order={self.order}, unit={self.unit})"
