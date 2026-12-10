"""
Step 2 (Experiment 1): Systematic MuJoCo vs. PyBullet Disagreement Sweep.
Sweeps shapes, contact regimes, physical parameters, and timesteps with
effective friction matched, saving results/exp1_sweep.json and 2 figures.
"""

import os
import sys
import json
import time
import platform
import datetime
import importlib.metadata as md

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import mujoco
import pybullet as pb

os.makedirs("results", exist_ok=True)

BLUE, GOLD, PLUM, GREY = "#2f6f9f", "#b8860b", "#9c4a78", "#8a8a8a"
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 9,
})

HALF = 0.05  # 5 cm characteristic radius / half-extent
G = -9.81


def quat_angle_deg(q_mj_wxyz, q_pb_xyzw):
    """Geodesic rotation error (degrees) handling [w,x,y,z] vs [x,y,z,w] and q == -q."""
    q1 = np.asarray(q_mj_wxyz, dtype=float)
    q2 = np.array([q_pb_xyzw[3], q_pb_xyzw[0], q_pb_xyzw[1], q_pb_xyzw[2]], dtype=float)
    q1 /= max(np.linalg.norm(q1), 1e-12)
    q2 /= max(np.linalg.norm(q2), 1e-12)
    dot = np.clip(abs(np.dot(q1, q2)), 0.0, 1.0)
    return float(np.degrees(2.0 * np.arccos(dot)))


def make_scene_cfg(regime, speed=1.2):
    if regime == "free_flight":
        return dict(pos=[0.0, 0.0, 1.2], vel=[speed, 0.0, 2.0], avel=[0.0, 0.0, 0.0], T=0.40)
    elif regime == "sliding":
        return dict(pos=[0.0, 0.0, HALF + 1e-4], vel=[speed, 0.0, 0.0], avel=[0.0, 0.0, 0.0], T=1.20)
    elif regime == "impact":
        return dict(pos=[0.0, 0.0, 0.45], vel=[speed, 0.0, 0.0], avel=[0.0, 6.0, 0.0], T=1.20)
    raise ValueError(f"Unknown regime: {regime}")


def run_mujoco(shape, regime, dt=1 / 480, iters=50, mu=0.6, mass=0.5, speed=1.2):
    s = make_scene_cfg(regime, speed=speed)
    if shape == "box":
        geom_attr = f'type="box" size="{HALF} {HALF} {HALF}"'
    elif shape == "sphere":
        geom_attr = f'type="sphere" size="{HALF}"'
    elif shape == "cylinder":
        geom_attr = f'type="cylinder" size="{HALF} {HALF}"'
    else:
        raise ValueError(shape)

    xml = f"""
    <mujoco>
      <option timestep="{dt}" gravity="0 0 {G}" integrator="implicitfast" iterations="{iters}"
              cone="pyramidal" impratio="1"/>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 .1" friction="{mu} 0.005 0.0001" solref="0.002 1"/>
        <body name="obj" pos="{s['pos'][0]} {s['pos'][1]} {s['pos'][2]}">
          <freejoint/>
          <geom {geom_attr} mass="{mass}" friction="{mu} 0.005 0.0001" solref="0.002 1"/>
        </body>
      </worldbody>
    </mujoco>"""

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qvel[:3] = s["vel"]
    data.qvel[3:6] = s["avel"]

    n_steps = int(round(s["T"] / dt))
    traj = np.zeros((n_steps, 3))
    for i in range(n_steps):
        mujoco.mj_step(model, data)
        traj[i] = data.qpos[:3]
    return traj, data.qpos[:3].copy(), data.qpos[3:7].copy()


def run_pybullet(shape, regime, dt=1 / 480, iters=50, mu=0.6, mass=0.5, speed=1.2, match_effective=True):
    s = make_scene_cfg(regime, speed=speed)
    cid = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(0, 0, G, physicsClientId=cid)
        pb.setPhysicsEngineParameter(
            fixedTimeStep=dt, numSolverIterations=iters, numSubSteps=1, physicsClientId=cid
        )
        floor = pb.createMultiBody(
            0, pb.createCollisionShape(pb.GEOM_PLANE, physicsClientId=cid), physicsClientId=cid
        )
        # PyBullet multiplies body frictions: floor=1.0 ensures effective mu == mu
        pb.changeDynamics(
            floor, -1, lateralFriction=(1.0 if match_effective else mu),
            restitution=0.0, physicsClientId=cid
        )

        if shape == "box":
            col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[HALF] * 3, physicsClientId=cid)
        elif shape == "sphere":
            col = pb.createCollisionShape(pb.GEOM_SPHERE, radius=HALF, physicsClientId=cid)
        elif shape == "cylinder":
            # Note: PyBullet takes FULL height (2 * HALF), whereas MuJoCo takes half-height
            col = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=HALF, height=2 * HALF, physicsClientId=cid)
        else:
            raise ValueError(shape)

        obj = pb.createMultiBody(mass, col, basePosition=s["pos"], physicsClientId=cid)
        pb.changeDynamics(
            obj, -1, lateralFriction=mu, restitution=0.0,
            linearDamping=0.0, angularDamping=0.0,
            spinningFriction=0.0, rollingFriction=0.0, physicsClientId=cid
        )
        pb.resetBaseVelocity(obj, s["vel"], s["avel"], physicsClientId=cid)

        n_steps = int(round(s["T"] / dt))
        traj = np.zeros((n_steps, 3))
        orn = (0.0, 0.0, 0.0, 1.0)
        for i in range(n_steps):
            pb.stepSimulation(physicsClientId=cid)
            pos, orn = pb.getBasePositionAndOrientation(obj, physicsClientId=cid)
            traj[i] = pos
        return traj, traj[-1].copy(), np.array(orn)
    finally:
        pb.disconnect(cid)


def compare_pair(shape, regime, **kw):
    tm, pm, qm = run_mujoco(shape, regime, **{k: v for k, v in kw.items() if k != "match_effective"})
    tp, pp, qp = run_pybullet(shape, regime, **kw)
    final_gap_cm = float(np.linalg.norm(pm - pp) * 100.0)
    rmse_cm = float(np.sqrt(np.mean(np.sum((tm - tp) ** 2, axis=1))) * 100.0)
    rot_deg = quat_angle_deg(qm, qp)
    return {"final_gap_cm": final_gap_cm, "rmse_cm": rmse_cm, "rot_deg": rot_deg}


def main():
    t0 = time.time()
    shapes = ["box", "sphere", "cylinder"]
    regimes = ["free_flight", "sliding", "impact"]

    # 1. Sweep A: Shape x Regime (Naive vs Effective-Matched)
    print("Running Sweep 1: Shape x Regime (Naive vs Effective Friction)...")
    sweep_shape = {}
    for sh in shapes:
        sweep_shape[sh] = {}
        for reg in regimes:
            naive = compare_pair(sh, reg, match_effective=False)
            matched = compare_pair(sh, reg, match_effective=True)
            sweep_shape[sh][reg] = {"naive": naive, "matched": matched}
            print(
                f"  {sh:<9} {reg:<12} | naive: {naive['final_gap_cm']:6.2f} cm "
                f"| matched: {matched['final_gap_cm']:6.2f} cm, {matched['rot_deg']:5.1f} deg"
            )

    # 2. Sweep B: Parameter Grid (Box, Effective Friction Matched)
    print("\nRunning Sweep 2: Parameter Grid (mu x mass x speed on Box)...")
    mus = [0.2, 0.4, 0.6, 0.8]
    masses = [0.2, 0.5, 2.0]
    speeds = [0.8, 1.5, 2.5]
    sweep_params = []
    for reg in ["sliding", "impact"]:
        for mu in mus:
            for mass in masses:
                for spd in speeds:
                    res = compare_pair("box", reg, mu=mu, mass=mass, speed=spd, match_effective=True)
                    sweep_params.append({"regime": reg, "mu": mu, "mass": mass, "speed": spd, **res})
    for reg in ["sliding", "impact"]:
        vals = [r["final_gap_cm"] for r in sweep_params if r["regime"] == reg]
        rvals = [r["rot_deg"] for r in sweep_params if r["regime"] == reg]
        print(
            f"  {reg:<8} (n={len(vals)}): pos gap mean={np.mean(vals):.2f} cm "
            f"(max {np.max(vals):.2f}) | rot mean={np.mean(rvals):.1f} deg (max {np.max(rvals):.1f})"
        )

    # 3. Sweep C: Timestep Convergence (All 3 Shapes, Sliding & Impact)
    print("\nRunning Sweep 3: Timestep Convergence vs. 1920 Hz Reference...")
    dts = [1 / 120, 1 / 240, 1 / 480, 1 / 960]
    dt_ref = 1 / 1920
    sweep_dt = {}
    for sh in shapes:
        sweep_dt[sh] = {}
        for reg in ["sliding", "impact"]:
            _, ref_m, _ = run_mujoco(sh, reg, dt=dt_ref)
            _, ref_p, _ = run_pybullet(sh, reg, dt=dt_ref, match_effective=True)
            rows = {"cross_cm": [], "mj_self_cm": [], "pb_self_cm": []}
            for dt in dts:
                _, pm, _ = run_mujoco(sh, reg, dt=dt)
                _, pp, _ = run_pybullet(sh, reg, dt=dt, match_effective=True)
                rows["cross_cm"].append(float(np.linalg.norm(pm - pp) * 100.0))
                rows["mj_self_cm"].append(float(np.linalg.norm(pm - ref_m) * 100.0))
                rows["pb_self_cm"].append(float(np.linalg.norm(pp - ref_p) * 100.0))
            sweep_dt[sh][reg] = rows
            print(
                f"  {sh:<9} {reg:<8} | cross 120->960 Hz: "
                f"{rows['cross_cm'][0]:.2f} -> {rows['cross_cm'][-1]:.2f} cm"
            )

    # --- Plot 1: Shape x Regime (Position + Orientation) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    x = np.arange(len(shapes))
    w = 0.25
    for i, reg in enumerate(regimes):
        pos_vals = [sweep_shape[sh][reg]["matched"]["final_gap_cm"] for sh in shapes]
        rot_vals = [sweep_shape[sh][reg]["matched"]["rot_deg"] for sh in shapes]
        col = [GREY, BLUE, PLUM][i]
        axes[0].bar(x + (i - 1) * w, pos_vals, width=w, color=col, label=reg.replace("_", " "))
        axes[1].bar(x + (i - 1) * w, rot_vals, width=w, color=col, label=reg.replace("_", " "))
    axes[0].set_xticks(x); axes[0].set_xticklabels(shapes)
    axes[0].set_ylabel("Final position gap (cm)")
    axes[0].set_title("Cross-Engine Position Gap (Effective Friction Matched)", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(shapes)
    axes[1].set_ylabel("Final orientation gap (deg)")
    axes[1].set_title("Cross-Engine Orientation Gap (SO(3) Geodesic)", loc="left")
    plt.tight_layout()
    plt.savefig("results/fig1_shape_regime.png", dpi=150)
    plt.close()

    # --- Plot 2: Impact Timestep Convergence Across Shapes ---
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
    rates = [1 / d for d in dts]
    for ax, sh in zip(axes, shapes):
        r = sweep_dt[sh]["impact"]
        ax.plot(rates, r["cross_cm"], marker="o", lw=2, color=PLUM, label="MuJoCo vs PyBullet")
        ax.plot(rates, r["mj_self_cm"], marker="s", lw=2, color=BLUE, label="MuJoCo vs 1920 Hz")
        ax.plot(rates, r["pb_self_cm"], marker="^", lw=2, color=GOLD, label="PyBullet vs 1920 Hz")
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.05)
        ax.set_xticks(rates); ax.set_xticklabels([f"{int(rt)}" for rt in rates])
        ax.set_xlabel("Simulation rate (Hz)")
        ax.set_title(f"Impact: {sh}", loc="left")
    axes[0].set_ylabel("Final position gap (cm)")
    axes[0].legend(frameon=False, fontsize=7.5)
    plt.tight_layout()
    plt.savefig("results/fig2_impact_dt_convergence.png", dpi=150)
    plt.close()

    # Save JSON
    def _ver(p):
        try:
            return md.version(p)
        except Exception:
            return "not installed"

    report = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "wall_clock_s": round(time.time() - t0, 2),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {p: _ver(p) for p in ["mujoco", "pybullet", "numpy", "matplotlib"]},
        },
        "sweep_shape_regime": sweep_shape,
        "sweep_params_box": sweep_params,
        "sweep_timestep": {"rates_hz": rates, "ref_hz": 1 / dt_ref, "results": sweep_dt},
    }
    with open("results/exp1_sweep.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[ok] Done in {time.time() - t0:.1f}s. Saved results/exp1_sweep.json and 2 figures.")


if __name__ == "__main__":
    main()