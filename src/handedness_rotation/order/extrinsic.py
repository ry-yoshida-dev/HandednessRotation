from collections.abc import Iterator
from enum import Enum

from cartesian_axis import Axis


class ExtrinsicRotationOrder(Enum):
    """
    Extrinsic rotation order for scipy.spatial.transform.Rotation.

    Attributes
    ----------
    XYZ: XYZ rotation order.
    XZY: XZY rotation order.
    YXZ: YXZ rotation order.
    YZX: YZX rotation order.
    ZXY: ZXY rotation order.
    ZYX: ZYX rotation order.
    """

    XYZ = "xyz"
    XZY = "xzy"
    YXZ = "yxz"
    YZX = "yzx"
    ZXY = "zxy"
    ZYX = "zyx"

    @property
    def as_upper(self) -> str:
        """
        Return the rotation order as uppercase.

        Returns
        -------
        str:
            The rotation order as uppercase.
        """
        return str(self.value).upper()

    @property
    def as_lower(self) -> str:
        """
        Return the rotation order as lowercase.

        Returns
        -------
        str:
            The rotation order as lowercase.
        """
        return str(self.value).lower()

    def __iter__(self) -> Iterator[Axis]:
        """
        Iterate axes in the rotation order.

        Returns
        -------
        Iterator[Axis]:
            The generator of the rotation order.
        """
        for axis in self.value:
            yield Axis(axis.upper())
