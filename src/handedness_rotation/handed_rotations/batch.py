from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Self, overload, override

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray, IntegerArray
from cartesian_axis import Axis, CoordinateHandedness
from rotation import BatchRotation, SingleRotation

from ..handed_rotation import HandedRotation
from ..handedness_mismatch_error import HandednessMismatchError
from .single import SingleHandedRotation


@dataclass(frozen=True, eq=False)
class BatchHandedRotation[S: SingleRotation](HandedRotation[BatchRotation[S]]):
    """
    N rotations in any batch representation of ``rotation``, sharing one handedness.

    Operations are vectorized as in ``rotation``. Composing with a single rotation
    broadcasts it over the batch, and two batches must have the same length. Every
    operand must have the same handedness.

    Parameters
    ----------
    rotations : BatchRotation
        The rotations, such as ``rotation.RotationMatrices``.
    coordinate_handedness : CoordinateHandedness
        Handedness shared by the frames before and after every rotation.

    Examples
    --------
    >>> import numpy as np
    >>> from rotation import RotationMatrices
    >>> generator = np.random.default_rng(0)
    >>> rotations = BatchHandedRotation(
    ...     rotations=RotationMatrices.random(4, generator),
    ...     coordinate_handedness=CoordinateHandedness.RIGHT,
    ... )
    >>> first = rotations[0]
    """

    rotations: BatchRotation[S]
    coordinate_handedness: CoordinateHandedness

    @classmethod
    def identity[T: SingleRotation](
        cls,
        representation: type[BatchRotation[T]],
        count: int,
        coordinate_handedness: CoordinateHandedness,
    ) -> BatchHandedRotation[T]:
        """
        Create ``count`` identity rotations.

        Parameters
        ----------
        representation : type[BatchRotation]
            Representation of the result, such as ``rotation.RotationMatrices``.
        count : int
            Number of rotations.
        coordinate_handedness : CoordinateHandedness
            Handedness of the result.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        """
        return BatchHandedRotation(
            rotations=representation.identity(count),
            coordinate_handedness=coordinate_handedness,
        )

    @classmethod
    def random[T: SingleRotation](
        cls,
        representation: type[BatchRotation[T]],
        count: int,
        generator: np.random.Generator,
        coordinate_handedness: CoordinateHandedness,
    ) -> BatchHandedRotation[T]:
        """
        Draw ``count`` rotations uniformly at random from SO(3).

        Parameters
        ----------
        representation : type[BatchRotation]
            Representation of the result.
        count : int
            Number of rotations.
        generator : numpy.random.Generator
            Source of randomness.
        coordinate_handedness : CoordinateHandedness
            Handedness of the result.

        Raises
        ------
        ValueError
            If ``count`` is negative.
        """
        return BatchHandedRotation(
            rotations=representation.random(count, generator),
            coordinate_handedness=coordinate_handedness,
        )

    @classmethod
    def from_rotations[T: SingleRotation, O: SingleRotation](
        cls,
        representation: type[BatchRotation[T]],
        rotations: Sequence[SingleHandedRotation[O]],
        coordinate_handedness: CoordinateHandedness,
    ) -> BatchHandedRotation[T]:
        """
        Gather single rotations into a batch.

        Parameters
        ----------
        representation : type[BatchRotation]
            Representation of the result.
        rotations : Sequence[SingleHandedRotation]
            Rotations to gather, possibly empty.
        coordinate_handedness : CoordinateHandedness
            Handedness of the result, which every rotation must have.

        Raises
        ------
        HandednessMismatchError
            If a rotation has a different handedness.
        """
        for rotation in rotations:
            if rotation.coordinate_handedness is not coordinate_handedness:
                raise HandednessMismatchError(
                    expected=coordinate_handedness,
                    actual=rotation.coordinate_handedness,
                )
        return BatchHandedRotation(
            rotations=representation.from_rotations(
                [rotation.rotation for rotation in rotations]
            ),
            coordinate_handedness=coordinate_handedness,
        )

    @property
    @override
    def representation(self) -> BatchRotation[S]:
        """Return the wrapped batch of rotations."""
        return self.rotations

    @property
    def angles(self) -> FloatArray:
        """
        Return the rotation angle of each rotation in radians, in [0, π], with shape (N,).

        Wrapped ``rotation.RotationVectors`` return their stored lengths instead,
        which may exceed π.
        """
        return self.rotations.angles

    def mean(self, weights: npt.ArrayLike | None = None) -> SingleHandedRotation[S]:
        """
        Return the mean rotation, which minimizes the weighted squared chordal distances.

        Parameters
        ----------
        weights : array_like or None, default None
            Non-negative weight of each rotation with shape (N,).

        Raises
        ------
        ValueError
            If the batch is empty or the weights are invalid.
        """
        return SingleHandedRotation(
            rotation=self.rotations.mean(weights),
            coordinate_handedness=self.coordinate_handedness,
        )

    def to_representation[T: SingleRotation](
        self, representation: type[BatchRotation[T]]
    ) -> BatchHandedRotation[T]:
        """
        Convert the wrapped rotations into another batch representation.

        Parameters
        ----------
        representation : type[BatchRotation]
            Representation of the result, such as ``rotation.Quaternions``.
        """
        return BatchHandedRotation(
            rotations=representation.from_rotation(self.rotations),
            coordinate_handedness=self.coordinate_handedness,
        )

    def to_opposite_handedness(self, flip_axis: Axis = Axis.Z) -> Self:
        """
        Express every rotation in the frames obtained by reflecting ``flip_axis``.

        See ``SingleHandedRotation.to_opposite_handedness``.

        Parameters
        ----------
        flip_axis : Axis, default Axis.Z
            Axis reflected by the change of basis.
        """
        half_turn = self._half_turn(flip_axis)
        reflected = (self.rotations.inverse @ half_turn).inverse @ half_turn
        return self._with_representation(reflected, self._opposite_handedness())

    def angles_to[O: SingleRotation](
        self, other: SingleHandedRotation[O] | BatchHandedRotation[O]
    ) -> FloatArray:
        """
        Return the angle in radians, in [0, π], from each rotation to ``other``.

        Parameters
        ----------
        other : SingleHandedRotation or BatchHandedRotation
            One rotation, or a batch of the same length, with the same handedness.

        Raises
        ------
        HandednessMismatchError
            If ``other`` has a different handedness.
        ValueError
            If ``other`` is a batch of a different length.
        """
        self._require_same_handedness(other.coordinate_handedness)
        return self.rotations.angles_to(other.representation)

    def is_close[O: SingleRotation](
        self,
        other: SingleHandedRotation[O] | BatchHandedRotation[O],
        *,
        atol: float = 1e-6,
    ) -> BoolArray:
        """
        Return whether each rotation equals ``other`` within an angle of ``atol`` radians.

        Parameters
        ----------
        other : SingleHandedRotation or BatchHandedRotation
            One rotation, or a batch of the same length, with the same handedness.
        atol : float, default 1e-6
            Largest angle in radians that counts as close.

        Raises
        ------
        HandednessMismatchError
            If ``other`` has a different handedness.
        ValueError
            If ``other`` is a batch of a different length.
        """
        return self.angles_to(other) <= atol

    def __matmul__[O: SingleRotation](
        self, other: SingleHandedRotation[O] | BatchHandedRotation[O]
    ) -> Self:
        """
        Return the compositions that apply ``other`` first and then each rotation.

        Raises
        ------
        HandednessMismatchError
            If ``other`` has a different handedness.
        ValueError
            If ``other`` is a batch of a different length.
        """
        self._require_same_handedness(other.coordinate_handedness)
        return self._with_representation(
            self.rotations @ other.representation, self.coordinate_handedness
        )

    def __rmatmul__[O: SingleRotation](self, other: SingleHandedRotation[O]) -> Self:
        """
        Return the compositions that apply each rotation first and then ``other``.

        Raises
        ------
        HandednessMismatchError
            If ``other`` has a different handedness.
        """
        self._require_same_handedness(other.coordinate_handedness)
        return self._with_representation(
            other.rotation @ self.rotations, self.coordinate_handedness
        )

    def __len__(self) -> int:
        """Return the number of rotations."""
        return len(self.rotations)

    @overload
    def __getitem__(self, index: int | np.integer) -> SingleHandedRotation[S]: ...

    @overload
    def __getitem__(
        self, index: slice | Sequence[int] | IntegerArray | BoolArray
    ) -> Self: ...

    def __getitem__(
        self, index: int | np.integer | slice | Sequence[int] | IntegerArray | BoolArray
    ) -> SingleHandedRotation[S] | Self:
        """
        Return one rotation for an integer, and a batch for a slice, a sequence of integers, or an array.

        Raises
        ------
        IndexError
            If ``index`` selects anything other than whole rotations.
        """
        selected = self.rotations[index]
        if isinstance(selected, BatchRotation):
            return self._with_representation(selected, self.coordinate_handedness)
        return SingleHandedRotation(
            rotation=selected, coordinate_handedness=self.coordinate_handedness
        )

    def __iter__(self) -> Iterator[SingleHandedRotation[S]]:
        """Iterate over the rotations one by one."""
        for rotation in self.rotations:
            yield SingleHandedRotation(
                rotation=rotation, coordinate_handedness=self.coordinate_handedness
            )

    @override
    def _with_representation(
        self,
        representation: BatchRotation[S],
        coordinate_handedness: CoordinateHandedness,
    ) -> Self:
        return replace(
            self, rotations=representation, coordinate_handedness=coordinate_handedness
        )
