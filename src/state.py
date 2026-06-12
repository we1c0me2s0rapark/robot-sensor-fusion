"""
@file state.py
@brief Shared state definition for robot and EKF

@details
Defines the structure and indexing of the system state vector used across
robot simulation, sensor models, and estimation (EKF).

State vector:
    [px, py, theta, v, omega]

where:
    px, py : position in metres
    theta  : heading in radians
    v      : linear velocity in m/s
    omega  : angular velocity in rad/s
"""

from enum import IntEnum


class StateIdx(IntEnum):
    """
    @brief Index mapping for the system state vector.

    @details
    Used across robot.py, sensors.py, and ekf.py to index into
    the state vector [px, py, theta, v, omega] without magic numbers.
    """
    PX = 0
    PY = 1
    THETA = 2
    V = 3
    OMEGA = 4


# State dimension (used for vector/matrix allocation)
STATE_DIM = 5   # [px, py, theta, v, omega]

# Measurement dimensions per sensor
ODOM_DIM = 2    # odometry: [v, omega]
MAG_DIM = 1     # magnetometer: [theta]