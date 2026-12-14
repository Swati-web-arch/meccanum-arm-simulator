"""Automated verification tests for the Part 1 wheel-load and traction model."""

import numpy as np
import pytest

import config
from model import RobotState, evaluate_model


def test_static_flat_ground_total_fz():
    """At rest on flat ground, total Fz equals total_mass * 9.81."""
    state = RobotState()
    out = evaluate_model(state)
    total_fz = sum(w.fz for w in out.wheels.values())
    assert total_fz == pytest.approx(out.total_mass * config.GRAVITY, rel=1e-6)


def test_wheel_forces_sum_to_required_wrench():
    """Wheel forces and moments sum to the required total force and moment."""
    state = RobotState(
        q=np.array([0.4, 0.7, -0.5]),
        qd=np.array([0.3, -0.2, 0.4]),
        qdd=np.array([0.1, 0.5, -0.3]),
        vx=0.4,
        vy=-0.2,
        wz=0.5,
        ax=0.8,
        ay=-0.6,
        alphaz=0.3,
        pitch=0.05,
        roll=-0.04,
    )
    out = evaluate_model(state)
    assert not out.is_tipping

    sum_f = np.zeros(3)
    sum_m = np.zeros(3)
    for name, w in out.wheels.items():
        f_w = np.array([w.fx, w.fy, w.fz])
        p_w = config.WHEEL_POSITIONS[name]
        sum_f += f_w
        sum_m += np.cross(p_w, f_w)

    np.testing.assert_allclose(sum_f, out.req_force, atol=1e-6)
    np.testing.assert_allclose(sum_m, out.req_moment, atol=1e-6)


def test_symmetric_pose_equal_left_right_loads():
    """A symmetric pose (q1=0, no lateral/yaw/roll) gives equal left and right loads."""
    state = RobotState(q=np.array([0.0, 0.6, -0.4]))
    out = evaluate_model(state)
    assert out.wheels["FL"].fz == pytest.approx(out.wheels["FR"].fz, rel=1e-6)
    assert out.wheels["RL"].fz == pytest.approx(out.wheels["RR"].fz, rel=1e-6)


def test_arm_reaching_forward_increases_front_loads():
    """Reaching the arm further forward increases front wheel loads."""
    state_up = RobotState(q=np.array([0.0, np.pi / 2, 0.0]))
    state_fwd = RobotState(q=np.array([0.0, 0.1, 0.0]))

    out_up = evaluate_model(state_up)
    out_fwd = evaluate_model(state_fwd)

    front_up = out_up.wheels["FL"].fz + out_up.wheels["FR"].fz
    front_fwd = out_fwd.wheels["FL"].fz + out_fwd.wheels["FR"].fz
    rear_fwd = out_fwd.wheels["RL"].fz + out_fwd.wheels["RR"].fz

    assert front_fwd > front_up
    assert front_fwd > rear_fwd


def test_pure_strafing_wheel_force_signs():
    """Pure leftward acceleration (ay > 0) produces Fy > 0 and expected Fx signs."""
    state = RobotState(q=np.array([0.0, np.pi / 2, 0.0]), ay=1.0)
    out = evaluate_model(state)

    # All wheels must push left (+y)
    for w in out.wheels.values():
        assert w.fy > 0.0

    # X-config signs: FL(-), FR(+), RL(+), RR(-)
    assert out.wheels["FL"].fx < 0.0
    assert out.wheels["FR"].fx > 0.0
    assert out.wheels["RL"].fx > 0.0
    assert out.wheels["RR"].fx < 0.0


def test_correction_never_increases_imbalance_or_breaks_limits():
    """Load correction never increases imbalance and always respects joint limits."""
    from correction import correct_wheel_loads

    for q_init in [
        np.array([0.0, 0.2, 0.0]),
        np.array([0.8, 0.5, -0.4]),
        np.array([-1.2, 1.0, 0.5]),
    ]:
        state = RobotState(q=q_init, ax=0.5, ay=-0.3)
        res = correct_wheel_loads(state)
        assert res.imbalance_after <= res.imbalance_before + 1e-9
        for i, (lo, hi) in enumerate(config.JOINT_LIMITS):
            assert lo - 1e-9 <= res.q_after[i] <= hi + 1e-9
