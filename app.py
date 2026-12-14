"""Interactive Streamlit dashboard for the 4WD Mecanum Mobile Manipulator."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from correction import correct_wheel_loads
from model import RobotState, evaluate_model
from simulation import build_time_series_figure, run_simulation

st.set_page_config(
    page_title="Mecanum Arm Load Simulator",
    page_icon="🤖",
    layout="wide",
)


def build_3d_robot_figure(state: RobotState, out) -> go.Figure:
    """Build an interactive 3D Plotly view of the chassis, wheels, arm, and loads."""
    fig = go.Figure()

    # Dual acrylic decks (wireframe/outline)
    lx, ly = config.HALF_WHEELBASE * 1.15, config.HALF_TRACK * 0.85
    for z_deck, label in [(0.05, "Lower Deck"), (0.10, "Upper Deck")]:
        xs = [-lx, lx, lx, -lx, -lx]
        ys = [-ly, -ly, ly, ly, -ly]
        zs = [z_deck] * 5
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs, mode="lines",
            line=dict(color="rgba(100, 149, 237, 0.7)", width=4),
            name=label, showlegend=(z_deck == 0.10),
        ))

    # Wheels + normal load bars
    fz_max = max(max(w.fz for w in out.wheels.values()), 1.0)
    for name, w in out.wheels.items():
        p = config.WHEEL_POSITIONS[name]
        color = "red" if w.lifted else ("orange" if w.friction_used > 1.0 else "#2ca02c")
        fig.add_trace(go.Scatter3d(
            x=[p[0]], y=[p[1]], z=[config.WHEEL_RADIUS],
            mode="markers+text",
            marker=dict(size=10, color=color, symbol="square"),
            text=[f"{name}: {w.fz:.2f} N"],
            textposition="top center",
            name=f"Wheel {name}",
            showlegend=False,
        ))
        # Load bar from ground
        bar_h = 0.12 * (w.fz / fz_max)
        fig.add_trace(go.Scatter3d(
            x=[p[0], p[0]], y=[p[1], p[1]], z=[0.0, bar_h],
            mode="lines",
            line=dict(color=color, width=8),
            showlegend=False,
        ))

    # 3-DOF Arm
    sh = config.SHOULDER_POS
    el = out.arm_elbow_pos
    tip = out.arm_tip_pos
    fig.add_trace(go.Scatter3d(
        x=[sh[0], el[0], tip[0]],
        y=[sh[1], el[1], tip[1]],
        z=[sh[2], el[2], tip[2]],
        mode="lines+markers",
        line=dict(color="#1f77b4", width=7),
        marker=dict(size=6, color="#ff7f0e"),
        name="3-DOF Arm",
    ))

    # Combined CoM
    com = out.com_pos
    fig.add_trace(go.Scatter3d(
        x=[com[0]], y=[com[1]], z=[com[2]],
        mode="markers",
        marker=dict(size=7, color="purple", symbol="diamond"),
        name="Combined CoM",
    ))

    fig.update_layout(
        height=480,
        margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(
            xaxis=dict(title="X (Forward) [m]", range=[-0.35, 0.35]),
            yaxis=dict(title="Y (Left) [m]", range=[-0.35, 0.35]),
            zaxis=dict(title="Z (Up) [m]", range=[0.0, 0.45]),
            aspectmode="cube",
        ),
        title="3D Robot, Arm & Wheel Normal Loads",
    )
    return fig


st.title("4WD Mecanum Mobile Manipulator — Wheel Load Simulator")

with st.sidebar:
    st.header("Arm & Payload")
    q1_deg = st.slider("Base Yaw q1 [deg]", -180, 180, 0, 5)
    q2_deg = st.slider("Shoulder Pitch q2 [deg]", -8, 160, 45, 2)
    q3_deg = st.slider("Elbow Pitch q3 [deg]", -135, 135, -35, 2)
    payload = st.slider("Payload Mass [kg]", 0.0, 1.0, float(config.DEFAULT_PAYLOAD_MASS), 0.05)

    st.header("Base Motion")
    vx = st.slider("Forward Speed vx [m/s]", -1.5, 1.5, 0.0, 0.1)
    vy = st.slider("Sideways Speed vy [m/s]", -1.5, 1.5, 0.0, 0.1)
    wz = st.slider("Yaw Rate ωz [rad/s]", -2.0, 2.0, 0.0, 0.1)
    ax = st.slider("Forward Accel ax [m/s²]", -3.0, 3.0, 0.0, 0.1)
    ay = st.slider("Sideways Accel ay [m/s²]", -3.0, 3.0, 0.0, 0.1)
    alphaz = st.slider("Yaw Accel αz [rad/s²]", -3.0, 3.0, 0.0, 0.1)

    st.header("Ground Slope")
    pitch_deg = st.slider("Ground Pitch [deg]", -20.0, 20.0, 0.0, 0.5)
    roll_deg = st.slider("Ground Roll [deg]", -20.0, 20.0, 0.0, 0.5)

state = RobotState(
    q=np.deg2rad([q1_deg, q2_deg, q3_deg]),
    vx=vx, vy=vy, wz=wz,
    ax=ax, ay=ay, alphaz=alphaz,
    pitch=np.deg2rad(pitch_deg),
    roll=np.deg2rad(roll_deg),
    payload_mass=payload,
)
out = evaluate_model(state)

tab_live, tab_motion = st.tabs(["Live Pose & Load Analysis", "Test Motion & CSV Export"])

with tab_live:
    col1, col2 = st.columns([1.3, 1.0])
    with col1:
        st.plotly_chart(build_3d_robot_figure(state, out), use_container_width=True)

    with col2:
        st.subheader("Per-Wheel Forces & Status")
        if out.is_tipping:
            st.error("TIPPING WARNING: Required moment exceeds support polygon!")
        elif out.any_lifted:
            st.warning("LIFT-OFF: One or more wheels have zero normal load.")
        else:
            st.success("All 4 wheels grounded.")

        rows = []
        for n in config.WHEEL_NAMES:
            w = out.wheels[n]
            rows.append({
                "Wheel": n,
                "Fz [N]": round(w.fz, 2),
                "Fx [N]": round(w.fx, 2),
                "Fy [N]": round(w.fy, 2),
                "Torque [N·m]": round(w.motor_torque, 3),
                "Friction Used": "∞" if np.isinf(w.friction_used) else round(w.friction_used, 3),
                "Lifted": w.lifted,
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.divider()
    st.subheader("Part 2: Wheel Load Correction")
    c_opt1, c_opt2 = st.columns([1, 2])
    with c_opt1:
        keep_tip = st.checkbox("Keep arm tip near current position", value=False)
        tip_rad = st.slider("Allowed tip radius [m]", 0.02, 0.20, 0.06, 0.01, disabled=not keep_tip)
        run_corr = st.button("Correct load", type="primary")

    if run_corr:
        tc = out.arm_tip_pos if keep_tip else None
        tr = tip_rad if keep_tip else None
        corr = correct_wheel_loads(state, tip_center=tc, tip_radius=tr)

        if corr.perfect_balance_possible:
            st.success(corr.message)
        else:
            st.info(corr.message)

        m1, m2, m3 = st.columns(3)
        m1.metric("Target Fz per Wheel", f"{corr.target_fz:.2f} N")
        m2.metric("Imbalance Reduction", f"{corr.reduction_pct:.1f} %")
        q_rec_deg = np.rad2deg(corr.q_after)
        dq_deg = np.rad2deg(corr.delta_q)
        m3.metric(
            "Recommended Angles [deg]",
            f"[{q_rec_deg[0]:.1f}, {q_rec_deg[1]:.1f}, {q_rec_deg[2]:.1f}]",
            delta=f"Δ [{dq_deg[0]:+.1f}, {dq_deg[1]:+.1f}, {dq_deg[2]:+.1f}]",
        )

        bar_fig = go.Figure(data=[
            go.Bar(name="Before [N]", x=list(config.WHEEL_NAMES), y=[corr.fz_before[n] for n in config.WHEEL_NAMES]),
            go.Bar(name="After [N]", x=list(config.WHEEL_NAMES), y=[corr.fz_after[n] for n in config.WHEEL_NAMES]),
        ])
        bar_fig.add_hline(y=corr.target_fz, line_dash="dash", line_color="green", annotation_text="Target")
        bar_fig.update_layout(barmode="group", height=350, title="Wheel Normal Loads: Before vs. After Correction")
        st.plotly_chart(bar_fig, use_container_width=True)

with tab_motion:
    st.subheader("Scripted 12s Test Motion")
    df_sim = run_simulation()
    st.plotly_chart(build_time_series_figure(df_sim), use_container_width=True)
    csv_bytes = df_sim.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Test Motion CSV",
        data=csv_bytes,
        file_name="test_motion.csv",
        mime="text/csv",
    )
