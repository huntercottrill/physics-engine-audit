"""
Experiment 2: Out-of-Sample System ID/Calibration Transfer.
Treats MuJoCo (nominal physics) as ground truth and fits PyBullet 
contact params to a training set of simulations, then evals 
in-distribution and out-of-distribution transfer.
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
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
import torch
import torch.nn as nn

os.makedirs("results", exist_ok=True)

HALF = 0.05
G = -9.81
DT = 1.0/480.0
ITERS = 50
MASS = 0.5
NOMINAL_MU = 0.6


# Scene Defns: Train vs. Held-out (In-Distribution & Out-of-Distribution)
# Scene = dict(name, shape, pos, vel, avel, T)
TRAIN_SLIDE_SCENES = [
    dict(name="slide_box_v0.8", shape="box", pos=[0, 0, HALF + 1e-4], vel=[0.8, 0, 0], avel=[0, 0, 0], T=1.0),
    dict(name="slide_box_v1.2", shape="box", pos=[0, 0, HALF + 1e-4], vel=[1.2, 0, 0], avel=[0, 0, 0], T=1.0),
    dict(name="slide_box_v1.6", shape="box", pos=[0, 0, HALF + 1e-4], vel=[1.6, 0, 0], avel=[0, 0, 0], T=1.0),
]

TRAIN_MIXED_SCENES = TRAIN_SLIDE_SCENES + [
    dict(name="impact_box_v1.0_w4", shape="box", pos=[0, 0, 0.35], vel=[1.0, 0, 0], avel=[0, 4.0, 0], T=1.2),
    dict(name="impact_box_v1.4_w6", shape="box", pos=[0, 0, 0.45], vel=[1.4, 0, 0], avel=[0, 6.0, 0], T=1.2),
]

TEST_SCENES = {
    # In-distribution: unseen sliding speeds & a different flat-sliding geometry
    "id_sliding": [
        dict(name="test_slide_v1.0", shape="box", pos=[0, 0, HALF + 1e-4], vel=[1.0, 0, 0], avel=[0, 0, 0], T=1.0),
        dict(name="test_slide_v2.0", shape="box", pos=[0, 0, HALF + 1e-4], vel=[2.0, 0, 0], avel=[0, 0, 0], T=1.2),
        dict(name="test_slide_cyl_v1.2", shape="cylinder", pos=[0, 0, HALF + 1e-4], vel=[1.2, 0, 0], avel=[0, 0, 0], T=1.0),
    ],
    # Out-of-distribution: unseen spinning impacts (sharp corners, high impulse, unseen shape)
    "ood_impact": [
        dict(name="test_imp_box_v0.8_w5", shape="box", pos=[0, 0, 0.40], vel=[0.8, 0, 0], avel=[0, 5.0, 0], T=1.2),
        dict(name="test_imp_box_v1.2_w6", shape="box", pos=[0, 0, 0.45], vel=[1.2, 0, 0], avel=[0, 6.0, 0], T=1.2),
        dict(name="test_imp_box_v1.8_w8", shape="box", pos=[0, 0, 0.50], vel=[1.8, 0, 0], avel=[0, 8.0, 0], T=1.2),
        dict(name="test_imp_box_v2.2_w3", shape="box", pos=[0, 0, 0.30], vel=[2.2, 0, 0], avel=[0, 3.0, 0], T=1.2),
        dict(name="test_imp_sph_v1.2_w6", shape="sphere", pos=[0, 0, 0.45], vel=[1.2, 0, 0], avel=[0, 6.0, 0], T=1.2),
    ],
}


# Ground Truth MuJoCo Simulation & Parameterized Candidate PyBullet Runners
def quat_angle_deg(q_mj_wxyz, q_pb_xyzw):
    q1 = np.asarray(q_mj_wxyz, dtype=float)
    q2 = np.array([q_pb_xyzw[3], q_pb_xyzw[0], q_pb_xyzw[1], q_pb_xyzw[2]], dtype=float)
    q1 /= max(np.linalg.norm(q1), 1e-12)
    q2 /= max(np.linalg.norm(q2), 1e-12)
    return float(np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0))))

def run_mujoco_scene(scene, mu=NOMINAL_MU):
    sh = scene["shape"]
    if sh == "box":
        geom = f'type="box" size="{HALF} {HALF} {HALF}"'
    elif sh == "sphere":
        geom = f'type="sphere" size="{HALF}"'
    elif sh == "cylinder":
        geom = f'type="cylinder" size="{HALF} {HALF}"'
    else:
        raise ValueError(sh)

    p = scene["pos"]
    xml = f"""
    <mujoco>
      <option timestep="{DT}" gravity="0 0 {G}" integrator="implicitfast" iterations="{ITERS}"
              cone="pyramidal" impratio="1"/>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 .1" friction="{mu} 0.005 0.0001" solref="0.002 1"/>
        <body name="obj" pos="{p[0]} {p[1]} {p[2]}">
          <freejoint/>
          <geom {geom} mass="{MASS}" friction="{mu} 0.005 0.0001" solref="0.002 1"/>
        </body>
      </worldbody>
    </mujoco>"""

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qvel[:3] = scene["vel"]
    data.qvel[3:6] = scene["avel"]

    n_steps = int(round(scene["T"] / DT))
    pos_traj = np.zeros((n_steps, 3))
    quat_traj = np.zeros((n_steps, 4))
    for i in range(n_steps):
        mujoco.mj_step(model, data)
        pos_traj[i] = data.qpos[:3]
        quat_traj[i] = data.qpos[3:7]
    return pos_traj, quat_traj

def run_pybullet_scene(scene, mu_eff=NOMINAL_MU, restitution=0.0, lin_damp=0.0, ang_damp=0.0):
    """Run one scene in PyBullet with tunable contact/damping parameters."""
    cid = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(0, 0, G, physicsClientId=cid)
        pb.setPhysicsEngineParameter(
            fixedTimeStep=DT, numSolverIterations=ITERS, numSubSteps=1, physicsClientId=cid
        )
        floor = pb.createMultiBody(
            0, pb.createCollisionShape(pb.GEOM_PLANE, physicsClientId=cid), physicsClientId=cid
        )
        # Floor friction = 1.0 so mu_eff directly controls effective sliding friction
        pb.changeDynamics(
            floor, -1, lateralFriction=1.0, restitution=1.0 if restitution > 0 else 0.0,
            physicsClientId=cid
        )

        sh = scene["shape"]
        if sh == "box":
            col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[HALF] * 3, physicsClientId=cid)
        elif sh == "sphere":
            col = pb.createCollisionShape(pb.GEOM_SPHERE, radius=HALF, physicsClientId=cid)
        elif sh == "cylinder":
            col = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=HALF, height=2 * HALF, physicsClientId=cid)
        else:
            raise ValueError(sh)

        obj = pb.createMultiBody(MASS, col, basePosition=scene["pos"], physicsClientId=cid)
        pb.changeDynamics(
            obj, -1,
            lateralFriction=float(mu_eff),
            restitution=float(restitution),
            linearDamping=float(lin_damp),
            angularDamping=float(ang_damp),
            spinningFriction=0.0,
            rollingFriction=0.0,
            physicsClientId=cid,
        )
        pb.resetBaseVelocity(obj, scene["vel"], scene["avel"], physicsClientId=cid)

        n_steps = int(round(scene["T"] / DT))
        pos_traj = np.zeros((n_steps, 3))
        quat_traj = np.zeros((n_steps, 4))
        for i in range(n_steps):
            pb.stepSimulation(physicsClientId=cid)
            pos, orn = pb.getBasePositionAndOrientation(obj, physicsClientId=cid)
            pos_traj[i] = pos
            quat_traj[i] = orn
        return pos_traj, quat_traj
    finally:
        pb.disconnect(cid)


# Trajectory Metrics & Combined SE(3) Loss Function
# Physically grounded conversion from degrees to cm at the object's surface:
# 1 degree rotation moves a corner at r = 5 cm by ~0.0873 cm
ROT_TO_CM = (HALF * 100.0) * (np.pi/180.0)

def quat_angles_deg_traj(q_mj_wxyz, q_pb_xyzw):
    """Vectorized geodesic rotation error (degrees) at every timestep."""
    q1 = np.asarray(q_mj_wxyz, dtype=float)
    q2 = np.column_stack([q_pb_xyzw[:, 3], q_pb_xyzw[:, 0], q_pb_xyzw[:, 1], q_pb_xyzw[:, 2]])
    q1 = q1 / np.maximum(np.linalg.norm(q1, axis=1, keepdims=True), 1e-12)
    q2 = q2 / np.maximum(np.linalg.norm(q2, axis=1, keepdims=True), 1e-12)
    dots = np.clip(np.abs(np.sum(q1 * q2, axis=1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))

def evaluate_trajectory(mj_pos, mj_quat, pb_pos, pb_quat):
    """Compare full MuJoCo and PyBullet trajectories across position and rotation."""
    pos_err_cm = np.linalg.norm(mj_pos - pb_pos, axis=1) * 100.0
    rot_err_deg = quat_angles_deg_traj(mj_quat, pb_quat)

    pos_rmse_cm = float(np.sqrt(np.mean(pos_err_cm ** 2)))
    rot_rmse_deg = float(np.sqrt(np.mean(rot_err_deg ** 2)))
    final_pos_cm = float(pos_err_cm[-1])
    final_rot_deg = float(rot_err_deg[-1])

    # Single scalar objective (cm-equivalent) balancing translation and rotation
    loss_cm = pos_rmse_cm + ROT_TO_CM * rot_rmse_deg
    return {
        "loss_cm": loss_cm,
        "pos_rmse_cm": pos_rmse_cm,
        "final_pos_cm": final_pos_cm,
        "rot_rmse_deg": rot_rmse_deg,
        "final_rot_deg": final_rot_deg,
    }

def cache_ground_truth(scenes):
    """Run MuJoCo ('reality') once per scene so calibration only re-runs PyBullet."""
    return {s["name"]: run_mujoco_scene(s, mu=NOMINAL_MU) for s in scenes}


# Derivative-free Multi-Start Calibration (Sys ID)
PARAM_NAMES = ("mu_eff", "restitution", "lin_damp", "ang_damp")
PARAM_BOUNDS = [
    (0.05, 1.50),  # mu_eff: effective lateral sliding friction
    (0.00, 0.90),  # restitution: coefficient of bounce
    (0.00, 0.50),  # lin_damp: linear air/velocity damping
    (0.00, 0.50),  # ang_damp: angular spin damping
]

# Three diverse starting points
DEFAULT_STARTS = [
    [0.36, 0.10, 0.05, 0.05],  # near naive uncalibrated PyBullet friction (0.6*0.6)
    [0.60, 0.00, 0.00, 0.00],  # exact analytic friction match
    [0.85, 0.25, 0.10, 0.10],  # high-friction, bouncy/damped prior
]

def calibrate_pybullet(train_scenes, gt_cache, starts=DEFAULT_STARTS, maxfev=400):
    """Fit PyBullet's 4 contact parameters to minimize mean trajectory loss on train_scenes."""
    def objective(theta):
        params = dict(zip(PARAM_NAMES, theta))
        losses = []
        for s in train_scenes:
            mj_pos, mj_quat = gt_cache[s["name"]]
            pb_pos, pb_quat = run_pybullet_scene(s, **params)
            losses.append(evaluate_trajectory(mj_pos, mj_quat, pb_pos, pb_quat)["loss_cm"])
        return float(np.mean(losses))

    best_res = None
    total_evals = 0
    for x0 in starts:
        res = minimize(
            objective,
            x0=np.array(x0, dtype=float),
            method="Powell",
            bounds=PARAM_BOUNDS,
            options={"maxfev": maxfev, "xtol": 1e-3, "ftol": 1e-3},
        )
        total_evals += int(res.nfev)
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    fitted = {k: float(v) for k, v in zip(PARAM_NAMES, best_res.x)}
    return fitted, float(best_res.fun), total_evals


# Learned Residual Physics (Hybrid Classical + PyTorch MLP)
def mj_to_xyzw(q_mj_wxyz):
    """Convert MuJoCo quaternion (wxyz) to PyBullet quaternion (xyzw)"""
    return np.asarray(q_mj_wxyz, dtype=float)[:, [1, 2, 3, 0]]

def canon_quat_xyzw(q_xyzw):
    """Enforce w >= 0 so q and -q are the same rotation"""
    q = np.asarray(q_xyzw, dtype=float).copy()
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    signs = np.where(q[:, 3:4] < 0, -1, 1)
    return q * signs

def quat_mult_xyzw(q1, q2):
    """Hamilton product of two quaternions (xyzw)"""
    ax, ay, az, aw = q1
    bx, by, bz, bw = q2
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=float)

def extract_pybullet_features(pos, quat):
    """Build 11 translation-invariant physical features per timestep from PyBullet rollout."""
    z = pos[:-1, 2:3]                                   # Height above ground
    lin_vel = (pos[1:] - pos[:-1]) / DT                 # Full 3D linear velocity (m/s)
    q_canon = canon_quat_xyzw(quat[:-1])                # Canonicalized orientation (w >= 0)

    rot = Rotation.from_quat(quat)
    rot_step = rot[1:] * rot[:-1].inv()
    ang_vel = rot_step.as_rotvec() / DT                 # Full 3D angular velocity (rad/s)

    x = np.hstack([z, lin_vel, q_canon, ang_vel])       # 11 features per timestep
    return x, rot_step

def build_residual_dataset(scenes, gt_cache, pb_params):
    """Collect (features, step-error targets) pairs across all training scenes."""
    X_list, Y_list = [], []
    for s in scenes:
        mj_pos, mj_quat = gt_cache[s["name"]]
        pb_pos, pb_quat = run_pybullet_scene(s, **pb_params)

        X, R_pb_step = extract_pybullet_features(pb_pos, pb_quat)

        # Target 1: 3D position step-residual (meters per step)
        dp_target = (mj_pos[1:] - mj_pos[:-1]) - (pb_pos[1:] - pb_pos[:-1])

        # Target 2: 3D rotation step-residual in tangent space (radians per step)
        R_mj = Rotation.from_quat(mj_to_xyzw(mj_quat))
        R_mj_step = R_mj[1:] * R_mj[:-1].inv()
        dr_target = (R_mj_step * R_pb_step.inv()).as_rotvec()

        X_list.append(X)
        Y_list.append(np.hstack([dp_target, dr_target]))

    return np.vstack(X_list), np.vstack(Y_list)


class ResidualPhysicsMLP(nn.Module):
    """Small 2-hidden-layer MLP predicting per-step SE(3) physics residuals."""
    def __init__(self, in_dim=11, hidden=64, out_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_residual_mlp(train_scenes, gt_cache, pb_params, seed=0, epochs=400, lr=3e-3):
    """Train one seeded ResidualPhysicsMLP on top of calibrated PyBullet rollouts."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_raw, Y_raw = build_residual_dataset(train_scenes, gt_cache, pb_params)

    # Standardize inputs/targets; floor x_std at 0.1 so constant sliding features
    # (like height z) don't explode when evaluated on out-of-distribution drops.
    x_mean = X_raw.mean(axis=0)
    x_std = np.maximum(X_raw.std(axis=0), 0.1)
    y_mean = Y_raw.mean(axis=0)
    y_std = np.maximum(Y_raw.std(axis=0), 1e-6)

    X_t = torch.tensor((X_raw - x_mean) / x_std, dtype=torch.float32)
    Y_t = torch.tensor((Y_raw - y_mean) / y_std, dtype=torch.float32)

    model = ResidualPhysicsMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(X_t), Y_t)
        loss.backward()
        opt.step()

    model.eval()
    return {
        "model": model,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "final_train_mse": float(loss.item()),
    }

def rollout_residual_mlp(scene, pb_params, mlp_bundle):
    """Run calibrated PyBullet, predict per-step residuals, and integrate the corrected SE(3) path."""
    pb_pos, pb_quat = run_pybullet_scene(scene, **pb_params)
    X, R_pb_step = extract_pybullet_features(pb_pos, pb_quat)

    X_norm = (X - mlp_bundle["x_mean"]) / mlp_bundle["x_std"]
    with torch.no_grad():
        pred_norm = mlp_bundle["model"](torch.tensor(X_norm, dtype=torch.float32)).numpy()

    pred_Y = pred_norm * mlp_bundle["y_std"] + mlp_bundle["y_mean"]
    pred_dp = pred_Y[:, :3]
    pred_dr = pred_Y[:, 3:]

    # Integrate corrected 3D positions via cumulative sum of corrected steps
    pb_dp = pb_pos[1:] - pb_pos[:-1]
    corr_pos = np.zeros_like(pb_pos)
    corr_pos[0] = pb_pos[0]
    corr_pos[1:] = pb_pos[0] + np.cumsum(pb_dp + pred_dp, axis=0)

    # Integrate corrected 3D orientations via Hamilton quaternion chaining
    q_step_corr = (Rotation.from_rotvec(pred_dr) * R_pb_step).as_quat()
    corr_quat = np.zeros_like(pb_quat)
    corr_quat[0] = pb_quat[0]
    q_curr = pb_quat[0].copy()
    for t in range(len(q_step_corr)):
        q_curr = quat_mult_xyzw(q_step_corr[t], q_curr)
        q_curr /= max(np.linalg.norm(q_curr), 1e-12)
        corr_quat[t + 1] = q_curr

    return corr_pos, corr_quat


# Multi-Start Trace & Eval Helpers
def calibrate_with_trace(train_scenes, gt_cache, starts=DEFAULT_STARTS, maxfev=400):
    """Run Powell from each starting guess separately so we can inspect parameter spread."""
    runs = []
    total_evals = 0
    for idx, x0 in enumerate(starts):
        fitted, loss_val, nfev = calibrate_pybullet(
            train_scenes, gt_cache, starts=[x0], maxfev=maxfev
        )
        total_evals += nfev
        runs.append({
            "start_idx": idx,
            "x0": {k: float(v) for k, v in zip(PARAM_NAMES, x0)},
            "fitted": fitted,
            "train_loss_cm": loss_val,
            "nfev": nfev,
        })

    best_run = min(runs, key=lambda r: r["train_loss_cm"])
    param_std = {
        k: float(np.std([r["fitted"][k] for r in runs], ddof=1))
        for k in PARAM_NAMES
    }
    return best_run["fitted"], best_run["train_loss_cm"], runs, param_std, total_evals

def eval_physics_method(scenes, gt_cache, pb_params):
    """Evaluate a deterministic PyBullet parameter vector across a list of scenes."""
    per_scene = {}
    for s in scenes:
        mj_pos, mj_quat = gt_cache[s["name"]]
        pb_pos, pb_quat = run_pybullet_scene(s, **pb_params)
        per_scene[s["name"]] = evaluate_trajectory(mj_pos, mj_quat, pb_pos, pb_quat)

    keys = ["loss_cm", "pos_rmse_cm", "final_pos_cm", "rot_rmse_deg", "final_rot_deg"]
    summary = {k: float(np.mean([per_scene[s["name"]][k] for s in scenes])) for k in keys}
    return {"mean": summary, "per_scene": per_scene}

def eval_residual_method(scenes, gt_cache, pb_params, mlp_bundles):
    """Evaluate 3-seed Residual MLPs and aggregate mean +/- sample std across seeds."""
    keys = ["loss_cm", "pos_rmse_cm", "final_pos_cm", "rot_rmse_deg", "final_rot_deg"]
    per_seed_means = []
    per_seed_details = {}

    for seed, bundle in mlp_bundles.items():
        per_scene = {}
        for s in scenes:
            mj_pos, mj_quat = gt_cache[s["name"]]
            corr_pos, corr_quat = rollout_residual_mlp(s, pb_params, bundle)
            per_scene[s["name"]] = evaluate_trajectory(mj_pos, mj_quat, corr_pos, corr_quat)

        seed_mean = {k: float(np.mean([per_scene[s["name"]][k] for s in scenes])) for k in keys}
        per_seed_means.append(seed_mean)
        per_seed_details[str(seed)] = {"mean": seed_mean, "per_scene": per_scene}

    mean_across = {k: float(np.mean([m[k] for m in per_seed_means])) for k in keys}
    std_across = {k: float(np.std([m[k] for m in per_seed_means], ddof=1)) for k in keys}
    return {"mean": mean_across, "std": std_across, "per_seed": per_seed_details}


# Main Experiment Execution
def main():
    t0 = time.time()
    seeds = [0, 1, 2]

    # Collect all unique scenes and cache MuJoCo ground truth
    all_scenes = (
        TRAIN_MIXED_SCENES
        + TEST_SCENES["id_sliding"]
        + TEST_SCENES["ood_impact"]
    )
    print("Caching MuJoCo ground truth for {} scenes...".format(len(all_scenes)))
    gt_cache = cache_ground_truth(all_scenes)

    # Classical Baselines
    # Naive PyBullet forgets multiplicative friction
    params_naive = {
        "mu_eff": NOMINAL_MU ** 2,
        "restitution": 0.0,
        "lin_damp": 0.0,
        "ang_damp": 0.0,
    }
    params_analytic = {
        "mu_eff": NOMINAL_MU,
        "restitution": 0.0,
        "lin_damp": 0.0,
        "ang_damp": 0.0,
    }

    # Multi-Start Derivative-Free Calibration
    print("\nCalibrating PyBullet on TRAIN_SLIDE_SCENES (3 starts)...")
    params_slide, loss_slide, trace_slide, std_slide, evals_slide = calibrate_with_trace(
        TRAIN_SLIDE_SCENES, gt_cache
    )
    print(f"  Best slide-only loss: {loss_slide:.4f} cm ({evals_slide} evals)")
    for r in trace_slide:
        f = r["fitted"]
        print(
            f"    Start {r['start_idx']}: mu={f['mu_eff']:.3f}, rest={f['restitution']:.3f}, "
            f"lin={f['lin_damp']:.3f}, ang={f['ang_damp']:.3f} | loss={r['train_loss_cm']:.4f} cm"
        )
    print(
        f"  Spread across starts (SD): mu={std_slide['mu_eff']:.3f}, "
        f"rest={std_slide['restitution']:.3f}, lin={std_slide['lin_damp']:.3f}, "
        f"ang={std_slide['ang_damp']:.3f}"
    )

    # Prove restitution carries ~0 signal on flat sliding (flat objective -> boundary drift)
    params_slide_no_bounce = {**params_slide, "restitution": 0.0}
    slide_with_bounce = eval_physics_method(TRAIN_SLIDE_SCENES, gt_cache, params_slide)["mean"]["loss_cm"]
    slide_no_bounce = eval_physics_method(TRAIN_SLIDE_SCENES, gt_cache, params_slide_no_bounce)["mean"]["loss_cm"]
    print(
        f"  [Identifiability check] Train sliding loss at rest={params_slide['restitution']:.3f}: "
        f"{slide_with_bounce:.6f} cm vs. rest=0.000: {slide_no_bounce:.6f} cm "
        f"(delta={abs(slide_with_bounce - slide_no_bounce):.6f} cm)"
    )

    print("\nCalibrating PyBullet on TRAIN_MIXED_SCENES (3 starts)...")
    params_mixed, loss_mixed, trace_mixed, std_mixed, evals_mixed = calibrate_with_trace(
        TRAIN_MIXED_SCENES, gt_cache
    )
    print(f"  Best mixed-scene loss: {loss_mixed:.4f} cm ({evals_mixed} evals)")
    for r in trace_mixed:
        f = r["fitted"]
        print(
            f"    Start {r['start_idx']}: mu={f['mu_eff']:.3f}, rest={f['restitution']:.3f}, "
            f"lin={f['lin_damp']:.3f}, ang={f['ang_damp']:.3f} | loss={r['train_loss_cm']:.4f} cm"
        )
    print(
        f"  Spread across starts (SD): mu={std_mixed['mu_eff']:.3f}, "
        f"rest={std_mixed['restitution']:.3f}, lin={std_mixed['lin_damp']:.3f}, "
        f"ang={std_mixed['ang_damp']:.3f}"
    )

    # Train 3-Seed Residual MLPs
    print(f"\nTraining 3-seed Residual Physics MLPs (seeds={seeds})...")
    mlps_analytic = {
        sd: train_residual_mlp(TRAIN_SLIDE_SCENES, gt_cache, params_analytic, seed=sd)
        for sd in seeds
    }
    mlps_slide = {
        sd: train_residual_mlp(TRAIN_SLIDE_SCENES, gt_cache, params_slide, seed=sd)
        for sd in seeds
    }
    mlps_mixed = {
        sd: train_residual_mlp(TRAIN_MIXED_SCENES, gt_cache, params_mixed, seed=sd)
        for sd in seeds
    }

    # Evaluate All Methods on Held-out Splits
    methods = [
        ("naive_pb", "Naive\nPyBullet"),
        ("analytic_fix", "Analytic\nFix"),
        ("calib_slide", "Calib\n(Slide)"),
        ("calib_mixed", "Calib\n(Mixed)"),
        ("resid_analytic", "Analytic +\nResMLP"),
        ("resid_slide", "Slide +\nResMLP"),
        ("resid_mixed", "Mixed +\nResMLP"),
    ]

    results = {}
    for split_name, scenes in TEST_SCENES.items():
        results[split_name] = {
            "naive_pb": eval_physics_method(scenes, gt_cache, params_naive),
            "analytic_fix": eval_physics_method(scenes, gt_cache, params_analytic),
            "calib_slide": eval_physics_method(scenes, gt_cache, params_slide),
            "calib_mixed": eval_physics_method(scenes, gt_cache, params_mixed),
            "resid_analytic": eval_residual_method(scenes, gt_cache, params_analytic, mlps_analytic),
            "resid_slide": eval_residual_method(scenes, gt_cache, params_slide, mlps_slide),
            "resid_mixed": eval_residual_method(scenes, gt_cache, params_mixed, mlps_mixed),
        }

    print("\n=== Held-Out Test Summary ===")
    for split_name in ["id_sliding", "ood_impact"]:
        print(f"\nSplit: {split_name}")
        print(f"  {'Method':<14} | {'Pos RMSE (cm)':<16} | {'Rot RMSE (deg)':<16} | {'Combined Loss':<16}")
        print("  " + "-" * 70)
        for key, _ in methods:
            entry = results[split_name][key]
            m = entry["mean"]
            if "std" in entry:
                s = entry["std"]
                print(
                    f"  {key:<14} | {m['pos_rmse_cm']:6.2f} +/- {s['pos_rmse_cm']:5.2f} "
                    f"| {m['rot_rmse_deg']:6.2f} +/- {s['rot_rmse_deg']:5.2f} "
                    f"| {m['loss_cm']:6.2f} +/- {s['loss_cm']:5.2f}"
                )
            else:
                print(
                    f"  {key:<14} | {m['pos_rmse_cm']:6.2f}           "
                    f"| {m['rot_rmse_deg']:6.2f}           "
                    f"| {m['loss_cm']:6.2f}"
                )

    # Plot 1: Calibration & Residual Transfer Comparison
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 8.5,
    })

    BLUE, PLUM = "#2f6f9f", "#9c4a78"
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.2))
    x = np.arange(len(methods))
    w = 0.36
    labels = [lbl for _, lbl in methods]

    for ax, metric, ylabel, title in [
        (axes[0], "pos_rmse_cm", "Mean Trajectory Position RMSE (cm)", "Position Error: In-Dist vs. OOD Impact"),
        (axes[1], "rot_rmse_deg", "Mean Trajectory Orientation RMSE (deg)", "Orientation Error: In-Dist vs. OOD Impact"),
    ]:
        id_vals = [results["id_sliding"][k]["mean"][metric] for k, _ in methods]
        id_errs = [results["id_sliding"][k].get("std", {}).get(metric, 0.0) for k, _ in methods]
        ood_vals = [results["ood_impact"][k]["mean"][metric] for k, _ in methods]
        ood_errs = [results["ood_impact"][k].get("std", {}).get(metric, 0.0) for k, _ in methods]

        b1 = ax.bar(x - w / 2, id_vals, width=w, yerr=id_errs, capsize=3, color=BLUE, label="In-Dist (Sliding)")
        b2 = ax.bar(x + w / 2, ood_vals, width=w, yerr=ood_errs, capsize=3, color=PLUM, label="OOD (Impact)")

        # Switch to symlog automatically if an OOD method blows up far beyond the median
        all_v = id_vals + ood_vals
        med_v = max(float(np.median(all_v)), 0.1)
        if max(all_v) / med_v > 6.0 and max(all_v) > 8.0:
            ax.set_yscale("symlog", linthresh=1.0)

        for bars, errs in [(b1, id_errs), (b2, ood_errs)]:
            for bar, err in zip(bars, errs):
                h = bar.get_height()
                ax.annotate(
                    f"{h:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h + err),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=7,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")

    axes[0].legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig("results/fig3_calibration_transfer.png", dpi=150)
    plt.close()

    # Plot 2: Parameter Identifiability Across Multi-Start Initializations
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    px = np.arange(len(PARAM_NAMES))
    markers = ["o", "s", "^"]
    colors = ["#2f6f9f", "#b8860b", "#9c4a78"]

    for ax, trace, title in [
        (axes[0], trace_slide, "Slide-Only Calibration (3 Starts)"),
        (axes[1], trace_mixed, "Mixed Calibration (3 Starts)"),
    ]:
        for idx, r in enumerate(trace):
            vals = [r["fitted"][k] for k in PARAM_NAMES]
            ax.scatter(
                px + (idx - 1) * 0.10, vals,
                marker=markers[idx], s=55, color=colors[idx],
                label=f"Start {idx} (loss={r['train_loss_cm']:.2f} cm)",
            )
        ax.axhline(NOMINAL_MU, ls="--", lw=1.0, color="#555555", alpha=0.7, label="True mu=0.6")
        ax.set_xticks(px)
        ax.set_xticklabels(PARAM_NAMES)
        ax.set_title(title, loc="left")
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    axes[0].set_ylabel("Fitted Parameter Value")
    plt.tight_layout()
    plt.savefig("results/fig4_param_identifiability.png", dpi=150)
    plt.close()

    # Save Full Reproducibility JSON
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
            "packages": {p: _ver(p) for p in ["mujoco", "pybullet", "numpy", "scipy", "torch", "matplotlib"]},
        },
        "seeds": seeds,
        "calibration": {
            "slide_only": {
                "best_params": params_slide,
                "best_train_loss_cm": loss_slide,
                "param_std_across_starts": std_slide,
                "total_evals": evals_slide,
                "starts": trace_slide,
                "restitution_flatness_check": {
                    "rest_fitted": params_slide["restitution"],
                    "train_slide_loss_fitted_cm": slide_with_bounce,
                    "train_slide_loss_zero_rest_cm": slide_no_bounce,
                    "delta_cm": abs(slide_with_bounce - slide_no_bounce),
                },
            },
            "mixed": {
                "best_params": params_mixed,
                "best_train_loss_cm": loss_mixed,
                "param_std_across_starts": std_mixed,
                "total_evals": evals_mixed,
                "starts": trace_mixed,
            },
        },
        "residual_mlp_train_mse": {
            "analytic_slide": {str(sd): mlps_analytic[sd]["final_train_mse"] for sd in seeds},
            "slide_only": {str(sd): mlps_slide[sd]["final_train_mse"] for sd in seeds},
            "mixed": {str(sd): mlps_mixed[sd]["final_train_mse"] for sd in seeds},
        },
        "test_results": results,
    }
    with open("results/exp2_calibration.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[ok] Done in {time.time() - t0:.1f}s. Saved results/exp2_calibration.json and 2 figures.")


if __name__ == "__main__":
    main()