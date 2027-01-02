"""Tests for SingleHandedRotation."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from rotation import Quaternion, QuaternionFormat, RotationMatrix, RotationVector
from units import AngleUnit

from handedness_rotation import (
    Axis,
    CoordinateHandedness,
    EulerAngles,
    ExtrinsicRotationOrder,
    HandednessMismatchError,
    IntrinsicRotationOrder,
    SingleHandedRotation,
)

RIGHT = CoordinateHandedness.RIGHT
LEFT = CoordinateHandedness.LEFT


def _matrix(
    value: FloatArray, handedness: CoordinateHandedness = RIGHT
) -> SingleHandedRotation[RotationMatrix]:
    return SingleHandedRotation(
        rotation=RotationMatrix(value=value), coordinate_handedness=handedness
    )


class TestFactories:
    @pytest.mark.parametrize("handedness", [RIGHT, LEFT])
    def test_identity_keeps_representation_and_tag(
        self, handedness: CoordinateHandedness
    ) -> None:
        """
        Verify identity wraps the requested representation with the tag.

        Input: Quaternion representation, each handedness.
        Output: identity quaternion with the given tag.
        """
        rotation = SingleHandedRotation.identity(Quaternion, handedness)
        assert isinstance(rotation.rotation, Quaternion)
        assert rotation.coordinate_handedness is handedness
        np.testing.assert_allclose(rotation.rotation_matrix, np.eye(3))

    def test_from_axis_angle_matches_elementary_matrix(
        self, rotation_z_90_matrix: FloatArray
    ) -> None:
        """
        Verify the elementary rotation about Z by 90 degrees.

        Input: Axis.Z, π/2.
        Output: the matrix mapping +X to +Y, for either handedness.
        """
        for handedness in (RIGHT, LEFT):
            rotation = SingleHandedRotation.from_axis_angle(
                RotationMatrix, Axis.Z, np.pi / 2.0, handedness
            )
            np.testing.assert_allclose(
                rotation.rotation_matrix, rotation_z_90_matrix, atol=1e-12
            )

    def test_random_is_reproducible(self) -> None:
        """
        Verify random draws depend only on the generator state.

        Input: two generators with the same seed.
        Output: close rotations.
        """
        first = SingleHandedRotation.random(
            RotationVector, np.random.default_rng(3), LEFT
        )
        second = SingleHandedRotation.random(
            RotationVector, np.random.default_rng(3), LEFT
        )
        assert first.is_close(second)

    def test_align_vectors_recovers_rotation(
        self, generic_rotation_matrix: FloatArray
    ) -> None:
        """
        Verify Kabsch estimation recovers a known rotation.

        Input: basis vectors and their images.
        Output: the generating rotation.
        """
        sources = np.eye(3)
        targets = sources @ generic_rotation_matrix.T
        estimated = SingleHandedRotation.align_vectors(
            RotationMatrix, sources, targets, RIGHT
        )
        np.testing.assert_allclose(
            estimated.rotation_matrix, generic_rotation_matrix, atol=1e-9
        )


class TestOperations:
    def test_inverse_and_power_keep_tag(
        self, generic_rotation_matrix: FloatArray
    ) -> None:
        """
        Verify inverse and power keep the handedness and representation.

        Input: LEFT-tagged matrix.
        Output: LEFT-tagged matrices; R @ R⁻¹ is the identity.
        """
        rotation = _matrix(generic_rotation_matrix, LEFT)
        for result in (rotation.inverse, rotation**0.5):
            assert result.coordinate_handedness is LEFT
            assert isinstance(result.rotation, RotationMatrix)
        identity = rotation @ rotation.inverse
        np.testing.assert_allclose(identity.rotation_matrix, np.eye(3), atol=1e-12)

    def test_compose_keeps_left_representation(self) -> None:
        """
        Verify composition returns the representation of the left operand.

        Input: XYZW quaternion @ rotation vector, both RIGHT.
        Output: XYZW quaternion equal to the matrix product.
        """
        left = SingleHandedRotation(
            rotation=Quaternion.from_rotation(
                RotationVector(value=np.array([0.4, 0.0, 0.0])),
                format=QuaternionFormat.XYZW,
            ),
            coordinate_handedness=RIGHT,
        )
        right = SingleHandedRotation.from_axis_angle(RotationVector, Axis.Y, 0.7, RIGHT)
        composed = left @ right
        assert isinstance(composed.rotation, Quaternion)
        assert composed.rotation.format is QuaternionFormat.XYZW
        np.testing.assert_allclose(
            composed.rotation_matrix,
            left.rotation_matrix @ right.rotation_matrix,
            atol=1e-12,
        )

    def test_compose_rejects_other_handedness(self) -> None:
        """
        Verify rotations of different handedness cannot be composed.

        Input: RIGHT @ LEFT.
        Output: HandednessMismatchError, which is a ValueError.
        """
        right = SingleHandedRotation.identity(RotationMatrix, RIGHT)
        left = SingleHandedRotation.identity(Quaternion, LEFT)
        with pytest.raises(HandednessMismatchError):
            _ = right @ left
        with pytest.raises(ValueError, match="handedness"):
            _ = right.is_close(left)

    def test_apply_and_extract_axis(self, rotation_z_90_matrix: FloatArray) -> None:
        """
        Verify apply rotates vectors and extract_axis_rotation returns columns.

        Input: 90° rotation about Z.
        Output: +X maps to +Y; the X column is +Y.
        """
        rotation = _matrix(rotation_z_90_matrix)
        np.testing.assert_allclose(rotation.apply([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
        np.testing.assert_allclose(
            rotation.extract_axis_rotation(Axis.X), [0.0, 1.0, 0.0]
        )

    def test_angle_and_angle_to(self) -> None:
        """
        Verify angle accessors.

        Input: rotations by 0.3 and 0.5 radians about Z.
        Output: angle 0.3 and distance 0.2.
        """
        first = SingleHandedRotation.from_axis_angle(RotationMatrix, Axis.Z, 0.3, RIGHT)
        second = SingleHandedRotation.from_axis_angle(Quaternion, Axis.Z, 0.5, RIGHT)
        assert first.angle == pytest.approx(0.3)
        assert first.angle_to(second) == pytest.approx(0.2)


class TestOppositeHandedness:
    @pytest.mark.parametrize("flip_axis", [Axis.X, Axis.Y, Axis.Z])
    def test_matches_reflection_conjugate(
        self, generic_rotation_matrix: FloatArray, flip_axis: Axis
    ) -> None:
        """
        Verify the result is D @ R @ D with the opposite tag.

        Input: generic rotation, each flip axis.
        Output: conjugated matrix tagged LEFT.
        """
        reflection = np.eye(3)
        reflection[flip_axis.to_index, flip_axis.to_index] = -1.0
        converted = _matrix(generic_rotation_matrix).to_opposite_handedness(flip_axis)
        assert converted.coordinate_handedness is LEFT
        np.testing.assert_allclose(
            converted.rotation_matrix,
            reflection @ generic_rotation_matrix @ reflection,
            atol=1e-12,
        )

    def test_keeps_quaternion_format_and_round_trips(self) -> None:
        """
        Verify the representation survives and converting twice restores the rotation.

        Input: XYZW quaternion tagged RIGHT.
        Output: XYZW quaternion tagged LEFT, then the original rotation tagged RIGHT.
        """
        rotation = SingleHandedRotation(
            rotation=Quaternion.random(
                np.random.default_rng(0), format=QuaternionFormat.XYZW
            ),
            coordinate_handedness=RIGHT,
        )
        converted = rotation.to_opposite_handedness(Axis.Y)
        assert isinstance(converted.rotation, Quaternion)
        assert converted.rotation.format is QuaternionFormat.XYZW
        restored = converted.to_opposite_handedness(Axis.Y)
        assert restored.coordinate_handedness is RIGHT
        assert restored.is_close(rotation)

    def test_accepts_every_matrix_that_rotation_accepts(self) -> None:
        """
        Verify a matrix at the edge of the orthogonality tolerance, such as one read from rounded values.

        Input: a diagonal of 1 ± 5e-6, which RotationMatrix accepts.
        Output: the same matrix tagged LEFT.
        """
        value = np.diag([1.0 + 5e-6, 1.0 - 5e-6, 1.0])
        converted = _matrix(value).to_opposite_handedness(Axis.X)
        assert converted.coordinate_handedness is LEFT
        np.testing.assert_allclose(converted.rotation_matrix, value, rtol=1e-15)


class TestEulerAngles:
    @pytest.mark.parametrize(
        "order", [IntrinsicRotationOrder.ZYX, ExtrinsicRotationOrder.XYZ]
    )
    def test_round_trip(
        self,
        generic_rotation_matrix: FloatArray,
        order: IntrinsicRotationOrder | ExtrinsicRotationOrder,
    ) -> None:
        """
        Verify Euler angles compose back to the same matrix.

        Input: generic rotation, intrinsic and extrinsic orders, degrees.
        Output: EulerAngles whose matrix equals the rotation.
        """
        angles: EulerAngles = _matrix(generic_rotation_matrix).to_euler_angles(
            order, AngleUnit.DEGREE
        )
        assert angles.order is order
        assert angles.is_degrees
        np.testing.assert_allclose(
            angles.rotation_matrix, generic_rotation_matrix, atol=1e-12
        )
