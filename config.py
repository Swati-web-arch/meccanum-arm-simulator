"""Configuration parameters for the 4WD Mecanum Mobile Manipulator simulation.

All physical dimensions, masses, limits, and environment constants are
centralized here. Values marked as placeholders are nominal estimates for the
ThinkRobotics Dual Layer 4WD chassis (RBC1019) + 3-DOF arm.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Coordinate Convention (Body Frame)
# ---------------------------------------------------------------------------
# +x: forward, +y: left, +z: up (right-handed frame)
# Origin: projection of chassis geometric center onto the ground plane (z = 0).

WHEEL_NAMES = ("FL", "FR", "RL", "RR")

# ---------------------------------------------------------------------------
# Chassis & Wheel Geometry (Placeholders - NOT measured)
# ---------------------------------------------------------------------------
HALF_WHEELBASE = 0.10  # [m] x-distance from center to front/rear axles
HALF_TRACK = 0.11      # [m] y-distance from center to left/right wheels
WHEEL_RADIUS = 0.048   # [m] mecanum wheel radius

# Wheel ground-contact positions in body frame [x, y, z]
WHEEL_POSITIONS = {
    "FL": np.array([+HALF_WHEELBASE, +HALF_TRACK, 0.0]),
    "FR": np.array([+HALF_WHEELBASE, -HALF_TRACK, 0.0]),
    "RL": np.array([-HALF_WHEELBASE, +HALF_TRACK, 0.0]),
    "RR": np.array([-HALF_WHEELBASE, -HALF_TRACK, 0.0]),
}

# Mecanum X-configuration traction unit-direction vectors (Fx, Fy) in body frame
# With x forward, y left:
#   FL and RR rollers push along (1, -1) / sqrt(2)
#   FR and RL rollers push along (1, +1) / sqrt(2)
# Neglecting roller friction, |Fy| = |Fx| on each wheel.
MECANUM_SIGNS = {
    "FL": -1.0,  # Fy = -Fx
    "FR": +1.0,  # Fy = +Fx
    "RL": +1.0,  # Fy = +Fx
    "RR": -1.0,  # Fy = -Fx
}

# ---------------------------------------------------------------------------
# Mass & Inertia (Placeholders - NOT measured)
# ---------------------------------------------------------------------------
CHASSIS_MASS = 2.5         # [kg]
CHASSIS_COM_HEIGHT = 0.07  # [m]
CHASSIS_COM_LOCAL = np.array([0.0, 0.0, CHASSIS_COM_HEIGHT])

# Approximate chassis inertia tensor about its CoM [Ixx, Iyy, Izz] (kg*m^2)
# Modeled as a uniform box of 0.24 m (L) x 0.22 m (W) x 0.08 m (H)
CHASSIS_INERTIA_DIAG = np.array([
    (1.0 / 12.0) * CHASSIS_MASS * (0.22**2 + 0.08**2),
    (1.0 / 12.0) * CHASSIS_MASS * (0.24**2 + 0.08**2),
    (1.0 / 12.0) * CHASSIS_MASS * (0.24**2 + 0.22**2),
])

# ---------------------------------------------------------------------------
# 3-DOF Robotic Arm Parameters (Placeholders - NOT measured)
# ---------------------------------------------------------------------------
# Joints:
#   q1: base yaw about +z (0 = facing +x forward, + = CCW / left)
#   q2: shoulder pitch (0 = horizontal forward, + = pitched upward)
#   q3: elbow pitch relative to link 1 (0 = straight, + = pitched upward)
SHOULDER_POS = np.array([0.0, 0.0, 0.12])  # [m] in body frame
LINK_LENGTHS = (0.15, 0.12)                # [m] (L1, L2)
LINK_MASSES = (0.20, 0.15)                 # [kg] (m1, m2)
DEFAULT_PAYLOAD_MASS = 0.20                # [kg]

# Joint angle limits [rad]
JOINT_LIMITS = (
    (-np.pi, np.pi),     # q1: base yaw
    (-0.15, 2.80),       # q2: shoulder pitch (keep above deck)
    (-2.40, 2.40),       # q3: elbow pitch
)

# Joint speed limits [rad/s] for trajectory load correction
JOINT_SPEED_LIMITS = np.array([2.0, 2.0, 2.0])

# Minimum clearance height above ground (z = 0) for arm links/tip
DECK_CLEARANCE_Z = 0.105  # [m] (top deck ~0.10 m)

# ---------------------------------------------------------------------------
# Environment & Motor Parameters
# ---------------------------------------------------------------------------
GRAVITY = 9.81   # [m/s^2]
MU = 0.7         # [-] tire-ground friction coefficient

# GB37-520 12V 330 RPM encoder motor (reference)
MOTOR_NO_LOAD_RPM = 330.0
MOTOR_RATED_TORQUE = 0.8  # [N*m] approximate reference
