"""Test-motion simulation, time-series DataFrame, Plotly charts, and CSV export."""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config
from model import RobotState, evaluate_model


def _smooth_step(tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """0->1 C2-smooth quintic step on tau in [0, 1], returning (s, sd, sdd)."""
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    sd = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    sdd = 60 * tau - 180 * tau**2 + 120 * tau**3
    return s, sd, sdd


def generate_test_motion(dt: float = 0.05) -> list[tuple[float, str, RobotState]]:
    """Generate a 12-second scripted test motion covering all required maneuvers."""
    t_arr = np.arange(0.0, 12.0 + 1e-9, dt)
    states: list[tuple[float, str, RobotState]] = []

    for t in t_arr:
        q = np.array([0.0, 1.2, -0.4])
        qd = np.zeros(3)
        qdd = np.zeros(3)
        vx = vy = wz = 0.0
        ax = ay = alphaz = 0.0

        if t < 2.0:
            phase = "1. Arm extends"
            dur = 2.0
            s, sd, sdd = _smooth_step(t / dur)
            dq = np.array([0.0, -1.0, 0.3])
            q = q + dq * s
            qd = dq * (sd / dur)
            qdd = dq * (sdd / dur**2)
        elif t < 4.0:
            phase = "2. Arm swings left"
            dur = 2.0
            s, sd, sdd = _smooth_step((t - 2.0) / dur)
            q = np.array([0.0, 0.2, -0.1])
            dq = np.array([np.pi / 2, 0.0, 0.0])
            q = q + dq * s
            qd = dq * (sd / dur)
            qdd = dq * (sdd / dur**2)
        elif t < 6.0:
            phase = "3. Drive forward"
            q = np.array([np.pi / 2, 0.2, -0.1])
            dur = 2.0
            s, sd, _ = _smooth_step((t - 4.0) / dur)
            v_target = 0.6
            vx = v_target * s
            ax = v_target * (sd / dur)
        elif t < 8.0:
            phase = "4. Strafe left & right"
            q = np.array([np.pi / 2, 0.2, -0.1])
            vx = 0.6
            tau = (t - 6.0) / 2.0  # 0 -> 1
            v_strafe = 0.5
            vy = v_strafe * np.sin(2.0 * np.pi * tau)
            ay = v_strafe * np.pi * np.cos(2.0 * np.pi * tau)
        elif t < 10.0:
            phase = "5. Turn (yaw)"
            q = np.array([np.pi / 2, 0.2, -0.1])
            vx = 0.6
            tau = (t - 8.0) / 2.0
            w_peak = 1.2
            wz = w_peak * np.sin(np.pi * tau)
            alphaz = w_peak * (np.pi / 2.0) * np.cos(np.pi * tau)
        else:
            phase = "6. Brake to stop"
            q = np.array([np.pi / 2, 0.2, -0.1])
            dur = 2.0
            s, sd, _ = _smooth_step((t - 10.0) / dur)
            v_start = 0.6
            vx = v_start * (1.0 - s)
            ax = -v_start * (sd / dur)

        states.append((
            float(t),
            phase,
            RobotState(
                q=q, qd=qd, qdd=qdd,
                vx=float(vx), vy=float(vy), wz=float(wz),
                ax=float(ax), ay=float(ay), alphaz=float(alphaz),
            ),
        ))

    return states


def run_simulation(states: list[tuple[float, str, RobotState]] | None = None) -> pd.DataFrame:
    """Run the Part 1 model over a sequence of states and return a DataFrame."""
    if states is None:
        states = generate_test_motion()

    rows = []
    for t, phase, st in states:
        out = evaluate_model(st)
        row = {
            "time_s": t,
            "phase": phase,
            "q1_rad": st.q[0],
            "q2_rad": st.q[1],
            "q3_rad": st.q[2],
            "vx_mps": st.vx,
            "vy_mps": st.vy,
            "wz_rps": st.wz,
            "ax_mps2": st.ax,
            "ay_mps2": st.ay,
            "alphaz_rps2": st.alphaz,
            "any_lifted": out.any_lifted,
            "is_tipping": out.is_tipping,
        }
        for n in config.WHEEL_NAMES:
            w = out.wheels[n]
            row[f"{n}_Fz"] = w.fz
            row[f"{n}_Fx"] = w.fx
            row[f"{n}_Fy"] = w.fy
            row[f"{n}_torque"] = w.motor_torque
            row[f"{n}_friction_used"] = w.friction_used
        rows.append(row)

    return pd.DataFrame(rows)


def build_time_series_figure(df: pd.DataFrame) -> go.Figure:
    """Create a 4-panel Plotly figure of Fz, Fx/Fy, motor torque, and friction used."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Normal Loads Fz [N]",
            "Longitudinal Traction Fx [N]",
            "Motor Torques [N*m]",
            "Friction Utilization [-]",
        ),
    )
    colors = {"FL": "#1f77b4", "FR": "#ff7f0e", "RL": "#2ca02c", "RR": "#d62728"}
    t = df["time_s"]

    for n in config.WHEEL_NAMES:
        c = colors[n]
        fig.add_trace(go.Scatter(x=t, y=df[f"{n}_Fz"], name=f"{n} Fz", line=dict(color=c), legendgroup=n), row=1, col=1)
        fig.add_trace(go.Scatter(x=t, y=df[f"{n}_Fx"], name=f"{n} Fx", line=dict(color=c), legendgroup=n, showlegend=False), row=1, col=2)
        fig.add_trace(go.Scatter(x=t, y=df[f"{n}_torque"], name=f"{n} τ", line=dict(color=c), legendgroup=n, showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(x=t, y=df[f"{n}_friction_used"], name=f"{n} μ", line=dict(color=c), legendgroup=n, showlegend=False), row=2, col=2)

    fig.add_hline(y=1.0, line_dash="dash", line_color="red", row=2, col=2)
    fig.update_layout(height=650, title_text="Test Motion Time-Series Outputs", hovermode="x unified")
    fig.update_xaxes(title_text="Time [s]")
    return fig


if __name__ == "__main__":
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    df = run_simulation()
    csv_path = out_dir / "test_motion.csv"
    df.to_csv(csv_path, index=False)

    fig = build_time_series_figure(df)
    html_path = out_dir / "test_motion_plots.html"
    fig.write_html(str(html_path))

    print(f"Simulated {len(df)} steps ({df['time_s'].iloc[-1]:.1f} s).")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved Plots: {html_path}")
    print(f"Any wheel lifted: {df['any_lifted'].any()}, Any tipping: {df['is_tipping'].any()}")
