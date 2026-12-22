from cartesian_axis import CoordinateHandedness


class HandednessMismatchError(ValueError):
    """
    Raised when rotations of different coordinate handedness are combined.

    Parameters
    ----------
    expected : CoordinateHandedness
        Handedness of the rotation the operation was called on.
    actual : CoordinateHandedness
        Handedness of the other operand.
    """

    def __init__(
        self, expected: CoordinateHandedness, actual: CoordinateHandedness
    ) -> None:
        self.expected: CoordinateHandedness = expected
        self.actual: CoordinateHandedness = actual
        super().__init__(
            f"Cannot combine rotations of different handedness: expected {expected.value}, got {actual.value}."
        )
