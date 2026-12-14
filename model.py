"""Physics-based Newton-Euler wheel load and mecanum traction model.

Implements Part 1:
- 3-DOF robotic arm forward kinematics, velocities, and accelerations
- Moving-base Newton-Euler dynamics (forward, sideways, yaw, centripetal, Coriolis)
- Ground slope (pitch & roll) and external tip wrench
- Statically indeterminate 4-wheel normal load distribution with lift-off handling
- Mecanum X-configuration minimum-norm traction solver
"""

from dataclasses import dataclass, field
import numpy as np
import config


@dataclass
class RobotState:
    """Instantaneous state of the mobile base, 3-DOF arm, and environment."""

    # Arm joint angles [rad]: (base_yaw q1, shoulder_pitch q2, elbow_pitch q3)
    q: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.8, -0.6]))
    qd: np.ndarray = field(default_factory=lambda: np.zeros(3))
    qdd: np.ndarray = field(default_factory=lambda: np.zeros(3))

    # Mobile base velocities in body frame: vx (forward), vy (left), wz (yaw rate)
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    # Mobile base accelerations in body frame: ax, ay, alphaz (yaw accel)
    ax: float = 0.0
    ay: float = 0.0
    alphaz: float = 0.0

    # Ground slope [rad]: pitch (nose up +), roll (left side up +)
    pitch: float = 0.0
    roll: float = 0.0

    # Payload mass [kg] and external wrench at arm tip in body frame
    payload_mass: float = config.DEFAULT_PAYLOAD_MASS
    ext_force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ext_moment: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class WheelResult:
    """Instantaneous forces, moments, and status for a single wheel."""

    name: str
    fz: float
    fx: float
    fy: float
    hub_moment: np.ndarray  # [Mx, My, Mz] about wheel hub [N*m]
    motor_torque: float     # Fx * wheel_radius [N*m]
    friction_used: float    # sqrt(Fx^2 + Fy^2) / (mu * Fz)
    lifted: bool


@dataclass
class ModelOutput:
    """Complete output of the Part 1 wheel-load model."""

    wheels: dict[str, WheelResult]
    req_force: np.ndarray   # [Fx, Fy, Fz] required from ground [N]
    req_moment: np.ndarray  # [Mx, My, Mz] required from ground about origin [N*m]
    arm_tip_pos: np.ndarray
    arm_elbow_pos: np.ndarray
    com_pos: np.ndarray     # Combined CoM in body frame [m]
    total_mass: float
    any_lifted: bool
    is_tipping: bool


def _point_kinematics_in_plane(
    q1: float, q1d: float, q1dd: float,
    r: float, rd: float, rdd: float,
    z: float, zd: float, zdd: float,
    shoulder_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert (r, z) in the rotated arm plane into 3D body-frame pos, vel, acc."""
    c1, s1 = np.cos(q1), np.sin(q1)

    p = np.array([
        shoulder_pos[0] + r * c1,
        shoulder_pos[1] + r * s1,
        shoulder_pos[2] + z,
    ])
    v = np.array([
        rd * c1 - r * s1 * q1d,
        rd * s1 + r * c1 * q1d,
        zd,
    ])
    a = np.array([
        (rdd - r * q1d**2) * c1 - (2.0 * rd * q1d + r * q1dd) * s1,
        (rdd - r * q1d**2) * s1 + (2.0 * rd * q1d + r * q1dd) * c1,
        zdd,
    ])
    return p, v, a


def arm_kinematics(
    q: np.ndarray,
    qd: np.ndarray | None = None,
    qdd: np.ndarray | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute body-frame pos, vel, acc for link1 CoM, link2 CoM, elbow, and tip."""
    if qd is None:
        qd = np.zeros(3)
    if qdd is None:
        qdd = np.zeros(3)

    q1, q2, q3 = float(q[0]), float(q[1]), float(q[2])
    q1d, q2d, q3d = float(qd[0]), float(qd[1]), float(qd[2])
    q1dd, q2dd, q3dd = float(qdd[0]), float(qdd[1]), float(qdd[2])

    L1, L2 = config.LINK_LENGTHS
    xs = config.SHOULDER_POS

    th = q2 + q3
    thd = q2d + q3d
    thdd = q2dd + q3dd

    c2, s2 = np.cos(q2), np.sin(q2)
    cth, sth = np.cos(th), np.sin(th)

    # Unit-length radial/vertical derivatives for angle q2
    def trig_derivs(ang_c, ang_s, d1, d2):
        # r = cos(ang), z = sin(ang)
        rd = -ang_s * d1
        zd = ang_c * d1
        rdd = -ang_c * d1**2 - ang_s * d2
        zdd = -ang_s * d1**2 + ang_c * d2
        return ang_c, rd, rdd, ang_s, zd, zdd

    r_u1, rd_u1, rdd_u1, z_u1, zd_u1, zdd_u1 = trig_derivs(c2, s2, q2d, q2dd)
    r_u2, rd_u2, rdd_u2, z_u2, zd_u2, zdd_u2 = trig_derivs(cth, sth, thd, thdd)

    # Link 1 CoM (0.5 * L1)
    l1_com = _point_kinematics_in_plane(
        q1, q1d, q1dd,
        0.5 * L1 * r_u1, 0.5 * L1 * rd_u1, 0.5 * L1 * rdd_u1,
        0.5 * L1 * z_u1, 0.5 * L1 * zd_u1, 0.5 * L1 * zdd_u1,
        xs,
    )
    # Elbow (L1)
    elbow = _point_kinematics_in_plane(
        q1, q1d, q1dd,
        L1 * r_u1, L1 * rd_u1, L1 * rdd_u1,
        L1 * z_u1, L1 * zd_u1, L1 * zdd_u1,
        xs,
    )
    # Link 2 CoM (L1 + 0.5 * L2)
    l2_com = _point_kinematics_in_plane(
        q1, q1d, q1dd,
        L1 * r_u1 + 0.5 * L2 * r_u2,
        L1 * rd_u1 + 0.5 * L2 * rd_u2,
        L1 * rdd_u1 + 0.5 * L2 * rdd_u2,
        L1 * z_u1 + 0.5 * L2 * z_u2,
        L1 * zd_u1 + 0.5 * L2 * zd_u2,
        L1 * zdd_u1 + 0.5 * L2 * zdd_u2,
        xs,
    )
    # Tip / Payload (L1 + L2)
    tip = _point_kinematics_in_plane(
        q1, q1d, q1dd,
        L1 * r_u1 + L2 * r_u2,
        L1 * rd_u1 + L2 * rd_u2,
        L1 * rdd_u1 + L2 * rdd_u2,
        L1 * z_u1 + L2 * z_u2,
        L1 * zd_u1 + L2 * zd_u2,
        L1 * zdd_u1 + L2 * zdd_u2,
        xs,
    )

    return {
        "link1_com": l1_com,
        "elbow": elbow,
        "link2_com": l2_com,
        "tip": tip,
    }


def _gravity_in_body(pitch: float, roll: float) -> np.ndarray:
    """Gravity vector in body frame for ground pitch (nose up +) and roll (left up +)."""
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    # R = Ry(pitch) @ Rx(roll); g_body = R^T @ [0, 0, -g]
    return config.GRAVITY * np.array([
        -sp * cr,
        sr,
        -cp * cr,
    ])


def _solve_normal_loads(fz_req: float, mx_req: float, my_req: float) -> tuple[dict[str, float], bool]:
    """Solve 4-wheel normal loads Fz = c0 + c1*x + c2*y with lift-off handling."""
    names = config.WHEEL_NAMES
    pos = np.array([config.WHEEL_POSITIONS[n] for n in names])
    xs = pos[:, 0]
    ys = pos[:, 1]

    if fz_req <= 0.0:
        return {n: 0.0 for n in names}, True

    # Closed-form planar solution for symmetric 4-wheel layout
    c0 = fz_req / 4.0
    c1 = -my_req / np.sum(xs**2)
    c2 = mx_req / np.sum(ys**2)
    fz = c0 + c1 * xs + c2 * ys

    if np.all(fz >= -1e-9):
        fz = np.maximum(fz, 0.0)
        return {n: float(fz[i]) for i, n in enumerate(names)}, False

    # One or more wheels lifted: redistribute onto grounded wheels
    active = fz > 0.0
    for _ in range(4):
        idx = np.where(active)[0]
        if len(idx) == 0:
            return {n: 0.0 for n in names}, True
        # Equilibrium equations for active wheels:
        # sum(Fz_i) = fz_req, sum(y_i * Fz_i) = mx_req, sum(-x_i * Fz_i) = my_req
        A_eq = np.vstack([
            np.ones(len(idx)),
            ys[idx],
            -xs[idx],
        ])
        b_eq = np.array([fz_req, mx_req, my_req])
        fz_sub, _, _, _ = np.linalg.lstsq(A_eq, b_eq, rcond=None)
        if np.all(fz_sub >= -1e-9):
            fz_out = np.zeros(4)
            fz_out[idx] = np.maximum(fz_sub, 0.0)
            # Check if equilibrium residual is significant (tipping)
            res = A_eq @ fz_out[idx] - b_eq
            is_tipping = bool(np.linalg.norm(res) > 1e-2)
            return {n: float(fz_out[i]) for i, n in enumerate(names)}, is_tipping
        # Drop the most negative wheel and retry
        worst_local = int(np.argmin(fz_sub))
        active[idx[worst_local]] = False

    return {n: 0.0 for n in names}, True


def _solve_mecanum_traction(fx_req: float, fy_req: float, mz_req: float) -> dict[str, tuple[float, float]]:
    """Minimum-norm solution for 4-wheel mecanum traction forces (Fx, Fy)."""
    names = config.WHEEL_NAMES
    A = np.zeros((3, 4))
    signs = np.zeros(4)
    for i, n in enumerate(names):
        s = config.MECANUM_SIGNS[n]
        signs[i] = s
        p = config.WHEEL_POSITIONS[n]
        A[0, i] = 1.0
        A[1, i] = s
        A[2, i] = p[0] * s - p[1]

    b = np.array([fx_req, fy_req, mz_req])
    fx, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return {n: (float(fx[i]), float(signs[i] * fx[i])) for i, n in enumerate(names)}


def evaluate_model(state: RobotState) -> ModelOutput:
    """Evaluate Part 1 wheel-load and traction model for a given RobotState."""
    kin = arm_kinematics(state.q, state.qd, state.qdd)

    a_b = np.array([state.ax, state.ay, 0.0])
    w_b = np.array([0.0, 0.0, state.wz])
    wd_b = np.array([0.0, 0.0, state.alphaz])
    g_b = _gravity_in_body(state.pitch, state.roll)

    m_c = config.CHASSIS_MASS
    m_1, m_2 = config.LINK_MASSES
    m_p = float(state.payload_mass)

    bodies = [
        (m_c, config.CHASSIS_COM_LOCAL, np.zeros(3), np.zeros(3)),
        (m_1, *kin["link1_com"]),
        (m_2, *kin["link2_com"]),
        (m_p, *kin["tip"]),
    ]

    f_req = np.zeros(3)
    m_req = np.array([0.0, 0.0, config.CHASSIS_INERTIA_DIAG[2] * state.alphaz])
    total_mass = 0.0
    com_weighted = np.zeros(3)

    for mass, p_i, v_rel, a_rel in bodies:
        if mass <= 0.0:
            continue
        a_i = (
            a_b
            + np.cross(wd_b, p_i)
            + np.cross(w_b, np.cross(w_b, p_i))
            + 2.0 * np.cross(w_b, v_rel)
            + a_rel
        )
        net_i = mass * (a_i - g_b)
        f_req += net_i
        m_req += np.cross(p_i, net_i)
        total_mass += mass
        com_weighted += mass * p_i

    tip_pos = kin["tip"][0]
    f_req -= np.asarray(state.ext_force, dtype=float)
    m_req -= np.cross(tip_pos, np.asarray(state.ext_force, dtype=float)) + np.asarray(state.ext_moment, dtype=float)

    fz_map, is_tipping = _solve_normal_loads(float(f_req[2]), float(m_req[0]), float(m_req[1]))
    traction_map = _solve_mecanum_traction(float(f_req[0]), float(f_req[1]), float(m_req[2]))

    wheels: dict[str, WheelResult] = {}
    any_lifted = False
    R = config.WHEEL_RADIUS
    mu = config.MU

    for n in config.WHEEL_NAMES:
        fz = fz_map[n]
        fx, fy = traction_map[n]
        lifted = fz <= 1e-6
        if lifted:
            any_lifted = True
            friction_used = float("inf") if (abs(fx) > 1e-6 or abs(fy) > 1e-6) else 0.0
        else:
            friction_used = float(np.hypot(fx, fy) / (mu * fz))

        hub_moment = np.array([fy * R, -fx * R, 0.0])
        motor_torque = fx * R
        wheels[n] = WheelResult(
            name=n,
            fz=fz,
            fx=fx,
            fy=fy,
            hub_moment=hub_moment,
            motor_torque=motor_torque,
            friction_used=friction_used,
            lifted=lifted,
        )

    return ModelOutput(
        wheels=wheels,
        req_force=f_req,
        req_moment=m_req,
        arm_tip_pos=tip_pos,
        arm_elbow_pos=kin["elbow"][0],
        com_pos=com_weighted / total_mass if total_mass > 0 else np.zeros(3),
        total_mass=total_mass,
        any_lifted=any_lifted,
        is_tipping=is_tipping,
    )
