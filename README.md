# 4WD Mecanum Mobile Manipulator — Wheel Load & Balance Simulator

A physics-based Python simulation for a **3-DOF robotic arm** mounted on a **ThinkRobotics Dual Layer 4WD mecanum chassis (RBC1019)**.

> **Note:** All physical dimensions, masses, and inertia values in `config.py` are **placeholder estimates** (not measured on hardware).

---

## Project Structure

- `config.py` — Single configuration file with all chassis, wheel, arm, payload, friction, and limit parameters.
- `model.py` — **Part 1**: 3-DOF arm kinematics and Newton–Euler wheel-load + mecanum traction model.
- `correction.py` — **Part 2**: `scipy.optimize` (SLSQP) wheel-load balancing solver (static + trajectory).
- `simulation.py` — Scripted 12-second test motion, time-series plots, and CSV export.
- `app.py` — Interactive Streamlit dashboard with 3D view, sliders, "Correct load" button, and CSV download.
- `tests/test_model.py` — Automated `pytest` verification suite.

---

## Quick Start

```powershell
# Run all verification tests
.venv\Scripts\python.exe -m pytest -v

# Run scripted test motion (writes outputs/test_motion.csv and outputs/test_motion_plots.html)
.venv\Scripts\python.exe simulation.py

# Launch live Streamlit dashboard
.venv\Scripts\streamlit.exe run app.py
```

---

## Modeling Assumptions

1. **Rigid Chassis on Equally Stiff Supports**: The 4-wheel normal-load problem is statically indeterminate. We assume a rigid chassis resting on 4 equally stiff springs/tires, so normal forces lie on a plane: $F_{z,i} = c_0 + c_1 x_i + c_2 y_i$.
2. **Lift-Off Handling**: Tires can only push, not pull ($F_{z,i} \ge 0$). If any wheel's planar load drops below zero, it is set to $0$ (lifted) and the remaining grounded wheels carry the load.
3. **Mecanum X-Configuration Traction**: With $+x$ forward and $+y$ left, rollers in an X-pattern produce traction along $(1, -1)$ for `FL`/`RR` and $(1, +1)$ for `FR`/`RL`, so $|F_y| = |F_x|$ on each wheel.
4. **Neglected Roller Friction**: Passive roller bearing friction is neglected; the 4 wheel traction forces are solved from the 3 planar equations ($F_x, F_y, M_z$) using the minimum-norm pseudoinverse.
5. **Point-Mass Arm Links**: Each arm link's mass is concentrated at its midpoint, and the payload is a point mass at the arm tip.
6. **Planar Base Motion**: The mobile base moves in the ground plane ($v_x, v_y, \omega_z$), while ground pitch and roll tilt the gravity vector in the robot's body frame.
7. **Placeholder Parameters**: All masses, link lengths, CoM heights, and motor/friction limits in `config.py` are unmeasured estimates.

---

## Equations Explained Simply (For Your Presentation)

### 1. Where Does Each Part of the Robot Move? (Kinematics)
The arm has 3 joints:
- $q_1$: **Base yaw** (turns left/right)
- $q_2$: **Shoulder pitch** (lifts arm up/down)
- $q_3$: **Elbow pitch** (bends forearm)

From these angles, we compute the 3D position $\mathbf{p}_i$, velocity $\dot{\mathbf{p}}_{b,i}$, and acceleration $\ddot{\mathbf{p}}_{b,i}$ of each link and the payload relative to the robot's body.

### 2. Total Force & Moment Needed from the Ground (Newton–Euler)
Because the robot base is also moving and turning, each mass $m_i$ experiences:
$$\mathbf{a}_i = \mathbf{a}_{\text{base}} + \dot{\boldsymbol{\omega}} \times \mathbf{p}_i + \boldsymbol{\omega} \times (\boldsymbol{\omega} \times \mathbf{p}_i) + 2\,\boldsymbol{\omega} \times \dot{\mathbf{p}}_{b,i} + \ddot{\mathbf{p}}_{b,i}$$
In plain words:
- $\mathbf{a}_{\text{base}}$: forward/sideways acceleration
- $\dot{\boldsymbol{\omega}} \times \mathbf{p}_i$: angular acceleration (starting/stopping a turn)
- $\boldsymbol{\omega} \times (\boldsymbol{\omega} \times \mathbf{p}_i)$: **centripetal** acceleration (pulling outward in a turn)
- $2\,\boldsymbol{\omega} \times \dot{\mathbf{p}}_{b,i}$: **Coriolis** acceleration (moving the arm while the base is spinning)

Summing $m_i(\mathbf{a}_i - \mathbf{g}_{\text{body}})$ over the chassis, arm links, and payload (minus any external force at the tip) gives the total force $\mathbf{F}_{\text{req}}$ and moment $\mathbf{M}_{\text{req}}$ the 4 wheels must supply.

### 3. Sharing the Vertical Load Across 4 Wheels ($F_z$)
With 4 wheels supporting a rigid chassis:
$$F_{z,i} = c_0 + c_1 x_i + c_2 y_i$$
- $c_0 = F_{z,\text{req}} / 4$ is the average load per wheel.
- $c_1$ shifts load **front-to-back** to balance pitch moment $M_y$.
- $c_2$ shifts load **left-to-right** to balance roll moment $M_x$.

### 4. Mecanum Wheel Traction ($F_x, F_y$) & Motor Torque
Each mecanum wheel pushes at $45^\circ$, so $F_{y,i} = \pm F_{x,i}$. We solve the 3 equations ($\sum F_{x,i} = F_{x,\text{req}}$, $\sum F_{y,i} = F_{y,\text{req}}$, $\sum (x_i F_{y,i} - y_i F_{x,i}) = M_{z,\text{req}}$) for the 4 wheel forces using the **minimum-norm** solution (smallest overall effort). Then:
- **Motor torque**: $\tau_i = F_{x,i} \cdot R_{\text{wheel}}$
- **Friction used**: $\eta_i = \frac{\sqrt{F_{x,i}^2 + F_{y,i}^2}}{\mu F_{z,i}}$ (if $\eta_i > 1$, the wheel slips).

### 5. Balancing the Wheel Loads (Part 2)
We use `scipy.optimize` (`SLSQP`) to adjust the arm joint angles $(q_1, q_2, q_3)$ to minimize:
$$\min_q \sum_{i=1}^{4} \left(F_{z,i}(q) - \frac{\sum F_z}{4}\right)^2 + w_{\text{move}} \|q - q_{\text{init}}\|^2$$
subject to joint limits, keeping the arm above the acrylic deck, and keeping all 4 wheels on the ground.
