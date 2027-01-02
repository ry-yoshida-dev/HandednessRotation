from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Self, override

import numpy as np
import numpy.typing as npt
from cartesian_axis import Axis, CoordinateHandedness
from rotation import RotationVector, SingleRotation
from scipy.spatial.transform import Rotation
from units import Angle, AngleUnit

from ..euler import EulerAngles
from ..handed_rotation import HandedRotation
from ..order import ExtrinsicRotationOrder, IntrinsicRotationOrder


@dataclass(frozen=True, eq=False)
class SingleHandedRotation[S: SingleRotation](HandedRotation[S]):
    """
    One rotation in any representation of ``rotation``, tagged with a handedness.

    Composition with ``@`` and comparison require the same handedness on both
    operands. Equality is identity-based, as in ``rotation``; compare with
    ``is_close``.

    Parameters
    ----------
    rotation : SingleRotation
        The rotation, such as ``rotation.RotationMatrix`` or ``rotation.Quaternion``.
    coordinate_handedness : CoordinateHandedness
        Handedness shared by the frames before and after the rotation.

    Examples
    --------
    >>> from rotation import Quaternion, RotationMatrix
    >>> right = CoordinateHandedness.RIGHT
    >>> about_z = SingleHandedRotation.from_axis_angle(RotationMatrix, Axis.Z, 0.5, right)
    >>> as_quaternion = about_z.to_representation(Quaternion)
    """

    rotation: S
    coordinate_handedness: CoordinateHandedness

    @classmethod
    def identity[T: SingleRotation](
        cls, representation: type[T], coordinate_handedness: CoordinateHandedness
    ) -> SingleHandedRotation[T]:
        """
        Create the identity rotation.

        Parameters
        ----------
        representation : type[SingleRotation]
            Representation of the result, such as ``rotation.RotationMatrix``.
        coordinate_handedness : CoordinateHandedness
            Handedness of the result.
        """
        return SingleHandedRotation(
            rotation=representation.identity(),
            coordinate_handedness=coordinate_handedness,
        )

    @classmethod
    def random[T: SingleRotation](
        cls,
        representation: type[T],
        generator: np.random.Generator,
        coordinate_handedness: CoordinateHandedness,
    ) -> SingleHandedRotation[T]:
        """
        Draw a rotation uniformly at random from SO(3).

        Parameters
        ----------
        representation : type[SingleRotation]
            Representation of the result.
        generator : numpy.random.Generator
            Source of randomness.
        coordinate_handedness : CoordinateHandedness
            Handedness of the result.
        """
        return SingleHandedRotation(
            rotation=representation.random(generator),
            coordinate_handedness=coordinate_handedness,
        )

    @classmethod
    def from_axis_angle[T: SingleRotation](
        cls,
        representation: type[T],
        axis: Axis,
        angle: float,
        coordinate_handedness: CoordinateHandedness,
    ) -> SingleHandedRotation[T]:
        """
        Create the rotation by ``angle`` radians about a coordinate axis.

        The matrix is the same for either handedness: a positive angle turns by the
        grip rule of the frame's own hand.

        Parameters
        ----------
        representation : type[SingleRotation]
            Representation of the result.
        axis : Axis
            Axis to rotate about.
        angle : float
            Rotation angle in radians.
        coordinate_handedness : CoordinateHandedness
            Handedness of the result.
        """
        return SingleHandedRotation(
            rotation=representation.from_rotation(
                RotationVector(value=axis.unit_vector * angle)
            ),
            coordinate_handedness=coordinate_handedness,
        )

    @classmethod
    def align_vectors[T: SingleRotation](
        cls,
        representation: type[T],
        sources: npt.ArrayLike,
        targets: npt.ArrayLike,
        coordinate_handedness: CoordinateHandedness,
        weights: npt.ArrayLike | None = None,
    ) -> SingleHandedRotation[T]:
        """
        Estimate the rotation that best maps ``sources`` onto ``targets``.

        Both vector sets must be given in frames of ``coordinate_handedness``.

        Parameters
        ----------
        representation : type[SingleRotation]
            Representation of the result.
        sources : array_like
            Vectors before the rotation, with shape (M, 3).
        targets : array_like
            Corresponding vectors after the rotation, with shape (M, 3).
        coordinate_handedness : CoordinateHandedness
            Handedness of the result.
        weights : array_like or None, default None
            Non-negative weight of each pair with shape (M,).

        Raises
        ------
        ValueError
            If the vectors or weights have invalid shapes or values.
        """
        return SingleHandedRotation(
            rotation=representation.align_vectors(sources, targets, weights),
            coordinate_handedness=coordinate_handedness,
        )

    @property
    @override
    def representation(self) -> S:
        """Return the wrapped rotation."""
        return self.rotation

    @property
    def angle(self) -> float:
        """
        Return the rotation angle in radians, in [0, π].

        A wrapped ``rotation.RotationVector`` returns its stored length instead,
        which may exceed π.
        """
        return self.rotation.angle

    def to_representation[T: SingleRotation](
        self, representation: type[T]
    ) -> SingleHandedRotation[T]:
        """
        Convert the wrapped rotation into another representation.

        Parameters
        ----------
        representation : type[SingleRotation]
            Representation of the result, such as ``rotation.Quaternion``.
        """
        return SingleHandedRotation(
            rotation=representation.from_rotation(self.rotation),
            coordinate_handedness=self.coordinate_handedness,
        )

    def to_opposite_handedness(self, flip_axis: Axis = Axis.Z) -> Self:
        """
        Express the rotation in the frames obtained by reflecting ``flip_axis``.

        Computes ``D @ R @ D`` for the reflection ``D`` of ``flip_axis``, which is a
        proper rotation again, and tags it with the opposite handedness. Choose the
        axis that the change of basis between your two conventions reflects.

        Parameters
        ----------
        flip_axis : Axis, default Axis.Z
            Axis reflected by the change of basis.
        """
        half_turn = self._half_turn(flip_axis)
        reflected = (self.rotation.inverse @ half_turn).inverse @ half_turn
        return self._with_representation(reflected, self._opposite_handedness())

    def to_euler_angles(
        self,
        order: IntrinsicRotationOrder | ExtrinsicRotationOrder,
        unit: AngleUnit,
    ) -> EulerAngles:
        """
        Return the Euler angles of the rotation in ``order``.

        The angles follow SciPy for the rotation matrix; the handedness tag does not
        change their signs.

        Parameters
        ----------
        order : IntrinsicRotationOrder or ExtrinsicRotationOrder
            Axis sequence of the angles.
        unit : AngleUnit
            Unit of the returned angles.
        """
        radians = Rotation.from_matrix(self.rotation_matrix).as_euler(
            order.value, degrees=False
        )
        angles = Angle(
            value=np.asarray(radians, dtype=np.float64), unit=AngleUnit.RADIAN
        )
        angles.convert_unit(unit)
        return EulerAngles(
            value=np.asarray(angles.value, dtype=np.float64), order=order, unit=unit
        )

    def angle_to[O: SingleRotation](self, other: SingleHandedRotation[O]) -> float:
        """
        Return the angle in radians, in [0, π], of the rotation from ``self`` to ``other``.

        Parameters
        ----------
        other : SingleHandedRotation
            Rotation with the same handedness.

        Raises
        ------
        HandednessMismatchError
            If ``other`` has a different handedness.
        """
        self._require_same_handedness(other.coordinate_handedness)
        return self.rotation.angle_to(other.rotation)

    def is_close[O: SingleRotation](
        self, other: SingleHandedRotation[O], *, atol: float = 1e-6
    ) -> bool:
        """
        Return whether ``other`` is the same rotation within an angle of ``atol`` radians.

        Parameters
        ----------
        other : SingleHandedRotation
            Rotation with the same handedness.
        atol : float, default 1e-6
            Largest angle in radians that counts as close.

        Raises
        ------
        HandednessMismatchError
            If ``other`` has a different handedness.
        """
        return self.angle_to(other) <= atol

    def __matmul__[O: SingleRotation](self, other: SingleHandedRotation[O]) -> Self:
        """
        Return the composition that applies ``other`` first and then ``self``.

        The result has the representation of ``self``. A batch on the right
        broadcasts ``self`` over it.

        Raises
        ------
        HandednessMismatchError
            If ``other`` has a different handedness.
        """
        if other.rotation_matrix.ndim != 2:
            # Let a batch on the right broadcast this rotation through its __rmatmul__.
            return NotImplemented
        self._require_same_handedness(other.coordinate_handedness)
        return self._with_representation(
            self.rotation @ other.rotation, self.coordinate_handedness
        )

    @override
    def _with_representation(
        self, representation: S, coordinate_handedness: CoordinateHandedness
    ) -> Self:
        return replace(
            self, rotation=representation, coordinate_handedness=coordinate_handedness
        )
