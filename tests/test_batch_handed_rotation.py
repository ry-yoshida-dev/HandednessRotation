"""Tests for BatchHandedRotation."""

from __future__ import annotations

import numpy as np
import pytest
from rotation import (
    Quaternion,
    Quaternions,
    RotationMatrices,
    RotationMatrix,
    RotationVectors,
)

from handedness_rotation import (
    Axis,
    BatchHandedRotation,
    CoordinateHandedness,
    HandednessMismatchError,
    SingleHandedRotation,
)

RIGHT = CoordinateHandedness.RIGHT
LEFT = CoordinateHandedness.LEFT


def _random(
    count: int, handedness: CoordinateHandedness = RIGHT, seed: int = 0
) -> BatchHandedRotation[RotationMatrix]:
    return BatchHandedRotation.random(
        RotationMatrices, count, np.random.default_rng(seed), handedness
    )


class TestFactories:
    def test_identity(self) -> None:
        """
        Verify identity creates the requested count and representation.

        Input: 3 quaternion identities tagged LEFT.
        Output: identity matrices with shape (3, 3, 3), tagged LEFT.
        """
        batch = BatchHandedRotation.identity(Quaternions, 3, LEFT)
        assert len(batch) == 3
        assert isinstance(batch.rotations, Quaternions)
        assert batch.coordinate_handedness is LEFT
        np.testing.assert_allclose(
            batch.rotation_matrix, np.broadcast_to(np.eye(3), (3, 3, 3))
        )

    def test_from_rotations_gathers_and_checks_tags(self) -> None:
        """
        Verify single rotations are gathered and their tags checked.

        Input: two RIGHT rotations, then one LEFT among them.
        Output: a batch of two, then HandednessMismatchError.
        """
        rotations = [
            SingleHandedRotation.from_axis_angle(RotationMatrix, Axis.X, 0.1, RIGHT),
            SingleHandedRotation.from_axis_angle(RotationMatrix, Axis.Y, 0.2, RIGHT),
        ]
        batch = BatchHandedRotation.from_rotations(RotationVectors, rotations, RIGHT)
        assert len(batch) == 2
        np.testing.assert_allclose(batch.angles, [0.1, 0.2])
        rotations.append(SingleHandedRotation.identity(RotationMatrix, LEFT))
        with pytest.raises(HandednessMismatchError):
            _ = BatchHandedRotation.from_rotations(RotationVectors, rotations, RIGHT)

    def test_from_rotations_accepts_empty(self) -> None:
        """
        Verify an empty sequence gives an empty batch.

        Input: no rotations.
        Output: batch of length 0.
        """
        empty: list[SingleHandedRotation[RotationMatrix]] = []
        assert (
            len(BatchHandedRotation.from_rotations(RotationMatrices, empty, LEFT)) == 0
        )


class TestIndexing:
    def test_integer_slice_and_iteration(self) -> None:
        """
        Verify indexing returns tagged singles and batches.

        Input: 4 random rotations tagged LEFT.
        Output: singles and sub-batches keep the tag and values.
        """
        batch = _random(4, LEFT)
        single = batch[1]
        assert isinstance(single, SingleHandedRotation)
        assert single.coordinate_handedness is LEFT
        np.testing.assert_allclose(
            single.rotation_matrix, batch[1:2].rotation_matrix.reshape(3, 3)
        )
        sub_batch = batch[1:3]
        assert len(sub_batch) == 2
        assert sub_batch.coordinate_handedness is LEFT
        assert [rotation.coordinate_handedness for rotation in batch] == [LEFT] * 4

    def test_sequence_of_integers_selects_a_batch(self) -> None:
        """
        Verify a list of integers selects a batch, as in ``rotation``.

        Input: 4 random rotations indexed with [2, 0].
        Output: a tagged batch of rotations 2 and 0.
        """
        batch = _random(4, LEFT)
        selected = batch[[2, 0]]
        assert isinstance(selected, BatchHandedRotation)
        assert selected.coordinate_handedness is LEFT
        np.testing.assert_array_equal(
            selected.rotation_matrix, batch.rotation_matrix[[2, 0]]
        )

    def test_zero_dimensional_array_selects_one_rotation(self) -> None:
        """
        Verify an array holding one integer selects a single rotation.

        Input: 4 random rotations indexed with a zero-dimensional array.
        Output: the tagged single rotation.
        """
        batch = _random(4)
        selected: object = batch[np.array(1)]
        assert isinstance(selected, SingleHandedRotation)


class TestComposition:
    def test_batch_with_single_on_either_side(self) -> None:
        """
        Verify a single rotation broadcasts over a batch from either side.

        Input: batch of 3 and one rotation, both RIGHT.
        Output: element-wise matrix products.
        """
        batch = _random(3)
        single = SingleHandedRotation.from_axis_angle(Quaternion, Axis.Z, 0.3, RIGHT)
        np.testing.assert_allclose(
            (batch @ single).rotation_matrix,
            batch.rotation_matrix @ single.rotation_matrix,
            atol=1e-12,
        )
        left_composed = single @ batch
        assert isinstance(left_composed, BatchHandedRotation)
        np.testing.assert_allclose(
            left_composed.rotation_matrix,
            single.rotation_matrix @ batch.rotation_matrix,
            atol=1e-12,
        )

    def test_batches_pair_element_wise(self) -> None:
        """
        Verify two batches compose element by element.

        Input: two batches of 3.
        Output: pairwise matrix products.
        """
        first = _random(3, seed=1)
        second = _random(3, seed=2).to_representation(Quaternions)
        np.testing.assert_allclose(
            (first @ second).rotation_matrix,
            first.rotation_matrix @ second.rotation_matrix,
            atol=1e-12,
        )

    def test_rejects_other_handedness(self) -> None:
        """
        Verify mixed handedness is rejected for composition and comparison.

        Input: RIGHT batch with LEFT single and LEFT batch.
        Output: HandednessMismatchError.
        """
        batch = _random(2)
        left_single = SingleHandedRotation.identity(RotationMatrix, LEFT)
        with pytest.raises(HandednessMismatchError):
            _ = batch @ left_single
        with pytest.raises(HandednessMismatchError):
            _ = left_single @ batch
        with pytest.raises(HandednessMismatchError):
            _ = batch.is_close(_random(2, LEFT))


class TestOperations:
    def test_inverse_mean_and_comparison(self) -> None:
        """
        Verify inverse, mean, and is_close keep the tag.

        Input: 5 random rotations tagged LEFT.
        Output: R @ R⁻¹ close to identity; the mean of identical rotations is that rotation.
        """
        batch = _random(5, LEFT)
        identity = SingleHandedRotation.identity(RotationMatrix, LEFT)
        assert np.all((batch @ batch.inverse).is_close(identity))
        repeated = BatchHandedRotation.from_rotations(
            RotationMatrices, [batch[0]] * 3, LEFT
        )
        mean = repeated.mean()
        assert mean.coordinate_handedness is LEFT
        assert mean.is_close(batch[0])

    @pytest.mark.parametrize("flip_axis", [Axis.X, Axis.Y, Axis.Z])
    def test_opposite_handedness_matches_single(self, flip_axis: Axis) -> None:
        """
        Verify the batch conversion equals converting each rotation.

        Input: 4 random rotations, each flip axis.
        Output: element-wise equal results tagged LEFT.
        """
        batch = _random(4).to_representation(Quaternions)
        converted = batch.to_opposite_handedness(flip_axis)
        assert converted.coordinate_handedness is LEFT
        assert isinstance(converted.rotations, Quaternions)
        for original, result in zip(batch, converted, strict=True):
            assert original.to_opposite_handedness(flip_axis).is_close(result)

    def test_opposite_handedness_accepts_every_accepted_matrix(self) -> None:
        """
        Verify matrices at the edge of the orthogonality tolerance.

        Input: two diagonals of 1 ± 5e-6, which RotationMatrices accepts.
        Output: the same matrices tagged LEFT.
        """
        value = np.tile(np.diag([1.0 + 5e-6, 1.0 - 5e-6, 1.0]), (2, 1, 1))
        batch = BatchHandedRotation(
            rotations=RotationMatrices(value=value),
            coordinate_handedness=CoordinateHandedness.RIGHT,
        )
        converted = batch.to_opposite_handedness(Axis.X)
        assert converted.coordinate_handedness is LEFT
        np.testing.assert_allclose(converted.rotation_matrix, value, rtol=1e-15)

    def test_apply_and_extract_axis(self) -> None:
        """
        Verify vectorized apply and axis extraction.

        Input: 3 random rotations.
        Output: R @ x for each, equal to the X columns.
        """
        batch = _random(3)
        rotated = batch.apply([1.0, 0.0, 0.0])
        np.testing.assert_allclose(
            rotated, batch.extract_axis_rotation(Axis.X), atol=1e-12
        )
        assert batch.extract_axis_rotation(Axis.Z).shape == (3, 3)
