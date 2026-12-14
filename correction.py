"""Part 2: Wheel load correction using scipy.optimize (SLSQP)."""

from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import config
from model import RobotState, arm_kinematics, evaluate_model


@dataclass
class CorrectionResult:
    """Result of wheel load balancing optimization."""

    q_before: np.ndarray
    q_after: np.ndarray
    delta_q: np.ndarray
    fz_before: dict[str, float]
    fz_after: dict[str, float]
    target_fz: float
    load_correction_needed: dict[str, float]
    imbalance_before: float
    imbalance_after: float
    reduction_pct: float
    perfect_balance_possible: bool
    message: str


def _imbalance(fz_dict: dict[str, float], target: float) -> float:
    return float(sum((v - target) ** 2 for v in fz_dict.values()))


def correct_wheel_loads(
    state: RobotState,
    move_penalty: float = 0.05,
    tip_center: np.ndarray | None = None,
    tip_radius: float | None = None,
    step_bounds: list[tuple[float, float]] | None = None,
) -> CorrectionResult:
    """Find joint angles q that minimize wheel-load imbalance sum((Fz - target)^2)."""
    q_init = np.asarray(state.q, dtype=float).copy()
    out_before = evaluate_model(state)
    fz_before = {n: out_before.wheels[n].fz for n in config.WHEEL_NAMES}
    target_fz = sum(fz_before.values()) / 4.0
    imb_before = _imbalance(fz_before, target_fz)

    bounds = step_bounds if step_bounds is not None else list(config.JOINT_LIMITS)

    def objective(q_vec: np.ndarray) -> float:
        st = replace(state, q=q_vec)
        out = evaluate_model(st)
        imb = sum((out.wheels[n].fz - target_fz) ** 2 for n in config.WHEEL_NAMES)
        pen = move_penalty * float(np.sum((q_vec - q_init) ** 2))
        return imb + pen

    constraints = [
        {
            "type": "ineq",
            "fun": lambda q_vec: float(arm_kinematics(q_vec)["elbow"][0][2] - config.DECK_CLEARANCE_Z),
        },
        {
            "type": "ineq",
            "fun": lambda q_vec: float(arm_kinematics(q_vec)["tip"][0][2] - config.DECK_CLEARANCE_Z),
        },
        {
            "type": "ineq",
            "fun": lambda q_vec: min(
                evaluate_model(replace(state, q=q_vec)).wheels[n].fz for n in config.WHEEL_NAMES
            ) - 0.05,
        },
    ]

    if tip_center is not None and tip_radius is not None:
        tc = np.asarray(tip_center, dtype=float)
        tr = float(tip_radius)
        constraints.append({
            "type": "ineq",
            "fun": lambda q_vec: tr - float(np.linalg.norm(arm_kinematics(q_vec)["tip"][0] - tc)),
        })

    res = minimize(
        objective,
        q_init,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 120, "ftol": 1e-6},
    )

    q_opt = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])
    out_after = evaluate_model(replace(state, q=q_opt))
    fz_after = {n: out_after.wheels[n].fz for n in config.WHEEL_NAMES}
    imb_after = _imbalance(fz_after, target_fz)

    # Never return a solution that increases imbalance
    if imb_after > imb_before + 1e-9:
        q_opt = q_init
        fz_after = fz_before
        imb_after = imb_before

    reduction_pct = (
        100.0 * (imb_before - imb_after) / imb_before if imb_before > 1e-9 else 0.0
    )
    max_err = max(abs(v - target_fz) for v in fz_after.values())
    perfect = max_err < 0.05

    if perfect:
        msg = "Balanced: all 4 wheel loads are within 0.05 N of target."
    else:
        msg = (
            f"Best-effort balance achieved (max deviation {max_err:.2f} N). "
            "Perfect balance is unreachable because the arm can only shift the "
            "combined CoM within its kinematic reach."
        )

    return CorrectionResult(
        q_before=q_init,
        q_after=q_opt,
        delta_q=q_opt - q_init,
        fz_before=fz_before,
        fz_after=fz_after,
        target_fz=target_fz,
        load_correction_needed={n: target_fz - fz_before[n] for n in config.WHEEL_NAMES},
        imbalance_before=imb_before,
        imbalance_after=imb_after,
        reduction_pct=reduction_pct,
        perfect_balance_possible=perfect,
        message=msg,
    )


def correct_trajectory(
    states: list[tuple[float, str, RobotState]],
    dt: float = 0.05,
) -> pd.DataFrame:
    """Apply wheel-load correction over a trajectory with joint speed limits."""
    rows = []
    q_prev: np.ndarray | None = None
    max_dq = config.JOINT_SPEED_LIMITS * dt

    for t, phase, st in states:
        if q_prev is None:
            bounds = list(config.JOINT_LIMITS)
        else:
            bounds = [
                (max(lim[0], float(q_prev[i] - max_dq[i])), min(lim[1], float(q_prev[i] + max_dq[i])))
                for i, lim in enumerate(config.JOINT_LIMITS)
            ]

        res = correct_wheel_loads(st, step_bounds=bounds)
        q_prev = res.q_after.copy()

        rows.append({
            "time_s": t,
            "phase": phase,
            "imbalance_before": res.imbalance_before,
            "imbalance_after": res.imbalance_after,
            "reduction_pct": res.reduction_pct,
            "q1_corr_rad": res.q_after[0],
            "q2_corr_rad": res.q_after[1],
            "q3_corr_rad": res.q_after[2],
        })

    return pd.DataFrame(rows)
