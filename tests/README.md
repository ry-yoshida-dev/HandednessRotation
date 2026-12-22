# tests

## Overview

Pytest suite for the `handedness_rotation` package: handedness tagging, factories, composition rules, handedness conversion, and Euler angle handling.

## Components

| Component | Description |
|-----------|-------------|
| [conftest.py](./conftest.py) | Shared fixtures (90° Z rotation, generic rotation matrix) |
| [test_axis.py](./test_axis.py) | `IntrinsicAxis3D`, `ExtrinsicAxis3D`, `RotationAxis` values |
| [test_order.py](./test_order.py) | `IntrinsicRotationOrder` / `ExtrinsicRotationOrder` values, iteration, case accessors |
| [test_single_handed_rotation.py](./test_single_handed_rotation.py) | `SingleHandedRotation` factories, composition rules, `to_opposite_handedness`, `to_euler_angles` |
| [test_batch_handed_rotation.py](./test_batch_handed_rotation.py) | `BatchHandedRotation` factories, gathering, indexing, broadcasting, and conversion |
| [test_euler_angles.py](./test_euler_angles.py) | `EulerAngles` validation, matrix composition order, unit handling, component accessors |
| [test_euler_index_mapper.py](./test_euler_index_mapper.py) | `EulerIndexMapper` index mapping and reordering to roll / pitch / yaw |

