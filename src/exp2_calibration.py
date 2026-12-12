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

def calibrate_pybullet(
    train_scenes, gt_cache, starts=DEFAULT_STARTS, maxfev=400, prior=None, prior_weight=0.0
):
    """Fit PyBullet's 4 contact parameters, optionally with a weak L2 MAP prior."""
    def objective(theta):
        params = dict(zip(PARAM_NAMES, theta))
        losses = []
        for s in train_scenes:
            mj_pos, mj_quat = gt_cache[s["name"]]
            pb_pos, pb_quat = run_pybullet_scene(s, **params)
            losses.append(evaluate_trajectory(mj_pos, mj_quat, pb_pos, pb_quat)["loss_cm"])
        val = float(np.mean(losses))
        if prior is not None and prior_weight > 0.0:
            diff = np.asarray(theta, dtype=float) - np.asarray(prior, dtype=float)
            val += float(prior_weight * np.sum(diff ** 2))
        return val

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


# Physics- & Uncertainty-Gated Residual Ensemble (GatedResMLP)
def compute_physics_mask(X):
    """Return (N, 1) mask: 1.0 only during active near-floor motion, 0.0 in free-flight or rest."""
    z = X[:, 0:1]                                     # height above floor (m)
    lin_speed = np.linalg.norm(X[:, 1:4], axis=1, keepdims=True)
    ang_speed = np.linalg.norm(X[:, 8:11], axis=1, keepdims=True)
    near_floor = z <= (2.0 * HALF)                    # within bounding diameter (10 cm)
    moving = (lin_speed > 0.01) | (ang_speed > 0.05)  # actively translating or spinning
    return (near_floor & moving).astype(np.float32)

def build_sequence_dataset(scenes, gt_cache, pb_params):
    """Keep each scene as an ordered trajectory for differentiable cumsum training."""
    seq_list = []
    for s in scenes:
        mj_pos, mj_quat = gt_cache[s["name"]]
        pb_pos, pb_quat = run_pybullet_scene(s, **pb_params)

        X, R_pb_step = extract_pybullet_features(pb_pos, pb_quat)
        mask = compute_physics_mask(X)

        dp_target = (mj_pos[1:] - mj_pos[:-1]) - (pb_pos[1:] - pb_pos[:-1])
        R_mj = Rotation.from_quat(mj_to_xyzw(mj_quat))
        R_mj_step = R_mj[1:] * R_mj[:-1].inv()
        dr_target = (R_mj_step * R_pb_step.inv()).as_rotvec()

        seq_list.append({"name": s["name"], "X": X, "mask": mask, "Y": np.hstack([dp_target, dr_target])})
    return seq_list

class GatedResidualMLP(nn.Module):
    """Zero-initialized, smoothly bounded residual MLP exposing pre-squash raw outputs."""
    def __init__(self, max_step_scale, in_dim=11, hidden=64, out_dim=6):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.head = nn.Linear(hidden, out_dim)
        # Zero-init output layer so training starts as an exact identity correction (zero residual)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("max_step_scale", torch.tensor(max_step_scale, dtype=torch.float32))

    def forward_raw(self, x):
        return self.head(self.backbone(x))

    def forward(self, x):
        return self.max_step_scale * torch.tanh(self.forward_raw(x))


def train_gated_residual_ensemble(train_scenes, gt_cache, pb_params, seeds=(0, 1, 2), epochs=350, lr=3e-3):
    """Train a 3-seed ensemble with multi-step trajectory loss and calibrate OOD gate tau."""
    seq_list = build_sequence_dataset(train_scenes, gt_cache, pb_params)

    X_all = np.vstack([sq["X"] for sq in seq_list])
    Y_all = np.vstack([sq["Y"] for sq in seq_list])
    x_mean = X_all.mean(axis=0)
    x_std = np.maximum(X_all.std(axis=0), 0.1)
    max_step_scale = np.maximum(2.0 * np.max(np.abs(Y_all), axis=0), 1e-5)

    seq_tensors = [
        (
            torch.tensor((sq["X"] - x_mean) / x_std, dtype=torch.float32),
            torch.tensor(sq["mask"], dtype=torch.float32),
            torch.tensor(sq["Y"], dtype=torch.float32),
        )
        for sq in seq_list
    ]

    models = []
    final_losses = {}
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = GatedResidualMLP(max_step_scale=max_step_scale)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            total_loss = 0.0
            for X_t, mask_t, Y_t in seq_tensors:
                pred = model(X_t) * mask_t

                # Differentiable multi-step trajectory RMSE via cumulative sum
                pred_pos_cum = torch.cumsum(pred[:, :3], dim=0)
                true_pos_cum = torch.cumsum(Y_t[:, :3], dim=0)
                pos_traj_rmse = torch.sqrt(
                    torch.mean(torch.sum((pred_pos_cum - true_pos_cum) ** 2, dim=1)) + 1e-12
                )

                pred_rot_cum = torch.cumsum(pred[:, 3:], dim=0)
                true_rot_cum = torch.cumsum(Y_t[:, 3:], dim=0)
                rot_traj_rmse = torch.sqrt(
                    torch.mean(torch.sum((pred_rot_cum - true_rot_cum) ** 2, dim=1)) + 1e-12
                )

                # Mild 1-step smoothness penalty so per-step errors don't oscillate and cancel
                step_mse = torch.mean(((pred - Y_t) / model.max_step_scale) ** 2)
                total_loss = total_loss + (pos_traj_rmse + HALF * rot_traj_rmse + 1e-3 * step_mse)

            loss = total_loss / len(seq_tensors)
            loss.backward()
            opt.step()

        model.eval()
        models.append(model)
        final_losses[str(sd)] = float(loss.item())

    # Calibrate uncertainty threshold tau from the 95th percentile of training ensemble spread
    active_X = np.vstack([sq["X"][sq["mask"][:, 0] > 0.5] for sq in seq_list])
    active_X_t = torch.tensor((active_X - x_mean) / x_std, dtype=torch.float32)
    with torch.no_grad():
        raw_stack = np.stack([m.forward_raw(active_X_t).numpy() for m in models], axis=0)
    sigma_train = np.sqrt(np.mean(np.var(raw_stack, axis=0, ddof=1), axis=1))
    tau = float(max(2.0 * np.percentile(sigma_train, 95), 1e-3))

    return {
        "models": models,
        "x_mean": x_mean,
        "x_std": x_std,
        "tau": tau,
        "train_sigma_p95": float(np.percentile(sigma_train, 95)),
        "final_train_loss": final_losses,
    }

def rollout_gated_ensemble(scene, pb_params, gated_bundle):
    """Roll out PyBullet corrected by the physics- and uncertainty-gated ensemble."""
    pb_pos, pb_quat = run_pybullet_scene(scene, **pb_params)
    X, R_pb_step = extract_pybullet_features(pb_pos, pb_quat)
    mask = compute_physics_mask(X)

    X_norm = (X - gated_bundle["x_mean"]) / gated_bundle["x_std"]
    X_t = torch.tensor(X_norm, dtype=torch.float32)
    with torch.no_grad():
        raw_stack = np.stack([m.forward_raw(X_t).numpy() for m in gated_bundle["models"]], axis=0)
        pred_stack = np.stack([m(X_t).numpy() for m in gated_bundle["models"]], axis=0)

    # Pre-tanh ensemble spread -> smooth abstention gate alpha in (0, 1]
    sigma = np.sqrt(np.mean(np.var(raw_stack, axis=0, ddof=1), axis=1, keepdims=True))
    alpha = np.exp(-((sigma / gated_bundle["tau"]) ** 2))
    pred_mean = np.mean(pred_stack, axis=0)

    gated_Y = mask * alpha * pred_mean
    pred_dp = gated_Y[:, :3]
    pred_dr = gated_Y[:, 3:]

    pb_dp = pb_pos[1:] - pb_pos[:-1]
    corr_pos = np.zeros_like(pb_pos)
    corr_pos[0] = pb_pos[0]
    corr_pos[1:] = pb_pos[0] + np.cumsum(pb_dp + pred_dp, axis=0)

    q_step_corr = (Rotation.from_rotvec(pred_dr) * R_pb_step).as_quat()
    corr_quat = np.zeros_like(pb_quat)
    corr_quat[0] = pb_quat[0]
    q_curr = pb_quat[0].copy()
    for t in range(len(q_step_corr)):
        q_curr = quat_mult_xyzw(q_step_corr[t], q_curr)
        q_curr /= max(np.linalg.norm(q_curr), 1e-12)
        corr_quat[t + 1] = q_curr

    active_idx = mask[:, 0] > 0.5
    mean_alpha = float(np.mean(alpha[active_idx])) if np.any(active_idx) else 0.0
    return corr_pos, corr_quat, mean_alpha, float(np.mean(mask))


def eval_gated_ensemble(scenes, gt_cache, pb_params, gated_bundle):
    """Evaluate the uncertainty-gated ensemble and record average gate openness alpha."""
    per_scene = {}
    alphas, active_fracs = [], []
    for s in scenes:
        mj_pos, mj_quat = gt_cache[s["name"]]
        corr_pos, corr_quat, mean_alpha, active_frac = rollout_gated_ensemble(s, pb_params, gated_bundle)
        metrics = evaluate_trajectory(mj_pos, mj_quat, corr_pos, corr_quat)
        metrics["mean_gate_alpha"] = mean_alpha
        metrics["active_mask_frac"] = active_frac
        per_scene[s["name"]] = metrics
        alphas.append(mean_alpha)
        active_fracs.append(active_frac)

    keys = ["loss_cm", "pos_rmse_cm", "final_pos_cm", "rot_rmse_deg", "final_rot_deg"]
    summary = {k: float(np.mean([per_scene[s["name"]][k] for s in scenes])) for k in keys}
    summary["mean_gate_alpha"] = float(np.mean(alphas))
    summary["active_mask_frac"] = float(np.mean(active_fracs))
    return {"mean": summary, "per_scene": per_scene}


# Velocity-only State-reset Residual MLP (Closed-Loop Inside PyBullet)
def run_mujoco_full_states(scene, mu=NOMINAL_MU):
    """Run MuJoCo and return (n_steps+1) world-frame states: pos, quat_xyzw, lin_vel, ang_vel."""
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
    mujoco.mj_forward(model, data)

    n_steps = int(round(scene["T"] / DT))
    pos = np.zeros((n_steps + 1, 3))
    quat_xyzw = np.zeros((n_steps + 1, 4))
    lin_vel = np.zeros((n_steps + 1, 3))
    ang_vel = np.zeros((n_steps + 1, 3))

    def _record(idx):
        pos[idx] = data.qpos[:3]
        qw = data.qpos[3:7]
        q_xyzw = np.array([qw[1], qw[2], qw[3], qw[0]], dtype=float)
        q_xyzw /= max(np.linalg.norm(q_xyzw), 1e-12)
        quat_xyzw[idx] = q_xyzw
        lin_vel[idx] = data.qvel[:3]
        # Freejoint qvel[3:6] is body-local in MuJoCo -> rotate into world frame for PyBullet
        ang_vel[idx] = Rotation.from_quat(q_xyzw).apply(data.qvel[3:6])

    _record(0)
    for i in range(n_steps):
        mujoco.mj_step(model, data)
        _record(i + 1)
    return pos, quat_xyzw, lin_vel, ang_vel

def _create_pb_scene(cid, scene, mu_eff=NOMINAL_MU, restitution=0.0, lin_damp=0.0, ang_damp=0.0):
    """Instantiate floor + object inside an open PyBullet client and return object body ID."""
    pb.setGravity(0, 0, G, physicsClientId=cid)
    pb.setPhysicsEngineParameter(
        fixedTimeStep=DT, numSolverIterations=ITERS, numSubSteps=1, physicsClientId=cid
    )
    floor = pb.createMultiBody(
        0, pb.createCollisionShape(pb.GEOM_PLANE, physicsClientId=cid), physicsClientId=cid
    )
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
    return obj

def _state_feature_11d(pos, quat_xyzw, lin_vel, ang_vel):
    """Build one 11D translation-invariant feature vector matching compute_physics_mask layout."""
    q = np.asarray(quat_xyzw, dtype=float)
    q = q / max(np.linalg.norm(q), 1e-12)
    if q[3] < 0.0:
        q = -q
    return np.concatenate([[pos[2]], lin_vel, q, ang_vel]).astype(np.float32)

def build_state_reset_dataset(scenes, pb_params):
    """Teacher-forced 1-step dataset: teleport PyBullet to MuJoCo state t, step once, log delta-v."""
    X_list, Y_list = [], []
    for s in scenes:
        mj_pos, mj_quat, mj_lin, mj_ang = run_mujoco_full_states(s, mu=NOMINAL_MU)
        cid = pb.connect(pb.DIRECT)
        try:
            obj = _create_pb_scene(cid, s, **pb_params)
            for t in range(len(mj_pos) - 1):
                feat = _state_feature_11d(mj_pos[t], mj_quat[t], mj_lin[t], mj_ang[t])
                if compute_physics_mask(feat[None, :])[0, 0] < 0.5:
                    continue  # skip free-flight and idle rest (engines match to ~0.00 cm)

                pb.resetBasePositionAndOrientation(
                    obj, mj_pos[t].tolist(), mj_quat[t].tolist(), physicsClientId=cid
                )
                pb.resetBaseVelocity(
                    obj, mj_lin[t].tolist(), mj_ang[t].tolist(), physicsClientId=cid
                )
                pb.stepSimulation(physicsClientId=cid)
                pb_lin_next, pb_ang_next = pb.getBaseVelocity(obj, physicsClientId=cid)

                dv_lin = mj_lin[t + 1] - np.asarray(pb_lin_next, dtype=float)
                dv_ang = mj_ang[t + 1] - np.asarray(pb_ang_next, dtype=float)
                X_list.append(feat)
                Y_list.append(np.concatenate([dv_lin, dv_ang]))
        finally:
            pb.disconnect(cid)

    return np.vstack(X_list), np.vstack(Y_list)

def train_state_reset_vel_seeds(train_scenes, pb_params, seeds=(0, 1, 2), epochs=500, lr=3e-3):
    """Train 3-seed zero-init bounded velocity-residual MLPs on teacher-forced 1-step targets."""
    X_raw, Y_raw = build_state_reset_dataset(train_scenes, pb_params)

    x_mean = X_raw.mean(axis=0)
    x_std = np.maximum(X_raw.std(axis=0), 0.1)
    y_std = np.maximum(Y_raw.std(axis=0), 1e-4)
    max_dv_scale = np.maximum(1.5 * np.max(np.abs(Y_raw), axis=0), 1e-4)

    X_t = torch.tensor((X_raw - x_mean) / x_std, dtype=torch.float32)
    Y_t = torch.tensor(Y_raw, dtype=torch.float32)
    y_std_t = torch.tensor(y_std, dtype=torch.float32)

    bundles = {}
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = GatedResidualMLP(max_step_scale=max_dv_scale)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            pred = model(X_t)
            loss = torch.mean(((pred - Y_t) / y_std_t) ** 2)
            loss.backward()
            opt.step()

        model.eval()
        bundles[sd] = {
            "model": model,
            "x_mean": x_mean,
            "x_std": x_std,
            "n_active_samples": int(len(X_raw)),
            "final_train_mse": float(loss.item()),
        }
    return bundles

def rollout_state_reset_vel(scene, pb_params, bundle):
    """Run PyBullet closed-loop, injecting predicted velocity residuals at active contact steps."""
    cid = pb.connect(pb.DIRECT)
    try:
        obj = _create_pb_scene(cid, scene, **pb_params)
        n_steps = int(round(scene["T"] / DT))
        pos_traj = np.zeros((n_steps, 3))
        quat_traj = np.zeros((n_steps, 4))

        for i in range(n_steps):
            pos_cur, quat_cur = pb.getBasePositionAndOrientation(obj, physicsClientId=cid)
            lin_cur, ang_cur = pb.getBaseVelocity(obj, physicsClientId=cid)
            feat = _state_feature_11d(pos_cur, quat_cur, lin_cur, ang_cur)
            is_active = compute_physics_mask(feat[None, :])[0, 0] > 0.5

            pb.stepSimulation(physicsClientId=cid)

            if is_active:
                x_norm = (feat - bundle["x_mean"]) / bundle["x_std"]
                with torch.no_grad():
                    dv = bundle["model"](torch.tensor(x_norm[None, :], dtype=torch.float32)).numpy()[0]
                lin_next, ang_next = pb.getBaseVelocity(obj, physicsClientId=cid)
                pb.resetBaseVelocity(
                    obj,
                    (np.asarray(lin_next, dtype=float) + dv[:3]).tolist(),
                    (np.asarray(ang_next, dtype=float) + dv[3:]).tolist(),
                    physicsClientId=cid,
                )

            pos_after, quat_after = pb.getBasePositionAndOrientation(obj, physicsClientId=cid)
            pos_traj[i] = pos_after
            quat_traj[i] = quat_after

        return pos_traj, quat_traj
    finally:
        pb.disconnect(cid)

def eval_state_reset_method(scenes, gt_cache, pb_params, bundles):
    """Evaluate 3-seed closed-loop velocity-residual MLPs and aggregate mean +/- SD."""
    keys = ["loss_cm", "pos_rmse_cm", "final_pos_cm", "rot_rmse_deg", "final_rot_deg"]
    per_seed_means = []
    per_seed_details = {}

    for seed, bundle in bundles.items():
        per_scene = {}
        for s in scenes:
            mj_pos, mj_quat = gt_cache[s["name"]]
            corr_pos, corr_quat = rollout_state_reset_vel(s, pb_params, bundle)
            per_scene[s["name"]] = evaluate_trajectory(mj_pos, mj_quat, corr_pos, corr_quat)

        seed_mean = {k: float(np.mean([per_scene[s["name"]][k] for s in scenes])) for k in keys}
        per_seed_means.append(seed_mean)
        per_seed_details[str(seed)] = {"mean": seed_mean, "per_scene": per_scene}

    mean_across = {k: float(np.mean([m[k] for m in per_seed_means])) for k in keys}
    std_across = {k: float(np.std([m[k] for m in per_seed_means], ddof=1)) for k in keys}
    return {"mean": mean_across, "std": std_across, "per_seed": per_seed_details}


# Multi-Start Trace & Eval Helpers
def calibrate_with_trace(
    train_scenes, gt_cache, starts=DEFAULT_STARTS, maxfev=400, prior=None, prior_weight=0.0
):
    """Run Powell from each starting guess separately so we can inspect parameter spread."""
    runs = []
    total_evals = 0
    for idx, x0 in enumerate(starts):
        fitted, loss_val, nfev = calibrate_pybullet(
            train_scenes, gt_cache, starts=[x0], maxfev=maxfev,
            prior=prior, prior_weight=prior_weight,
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

    # Weak L2 prior: wrong on friction (0.50 vs true 0.60), zero bounce/damping default
    PRIOR_THETA = [0.50, 0.00, 0.00, 0.00]
    PRIOR_WEIGHT = 0.05
    print("\nCalibrating PyBullet on TRAIN_SLIDE_SCENES with weak L2 prior (3 starts)...")
    params_slide_prior, loss_slide_prior, trace_slide_prior, std_slide_prior, evals_slide_prior = (
        calibrate_with_trace(
            TRAIN_SLIDE_SCENES, gt_cache, prior=PRIOR_THETA, prior_weight=PRIOR_WEIGHT
        )
    )
    print(f"  Best slide+prior obj: {loss_slide_prior:.4f} cm ({evals_slide_prior} evals)")
    for r in trace_slide_prior:
        f = r["fitted"]
        print(
            f"    Start {r['start_idx']}: mu={f['mu_eff']:.3f}, rest={f['restitution']:.3f}, "
            f"lin={f['lin_damp']:.3f}, ang={f['ang_damp']:.3f} | obj={r['train_loss_cm']:.4f} cm"
        )
    print(
        f"  Spread across starts (SD): mu={std_slide_prior['mu_eff']:.3f}, "
        f"rest={std_slide_prior['restitution']:.3f}, lin={std_slide_prior['lin_damp']:.3f}, "
        f"ang={std_slide_prior['ang_damp']:.3f}"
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

    print("Training 3-seed GatedResMLP ensemble (slide-only, multi-step + uncertainty gate)...")
    gated_analytic = train_gated_residual_ensemble(
        TRAIN_SLIDE_SCENES, gt_cache, params_analytic, seeds=seeds
    )
    print(
        f"  GatedResMLP calibrated tau={gated_analytic['tau']:.4f} "
        f"(train p95 sigma={gated_analytic['train_sigma_p95']:.4f})"
    )

    print("Training 3-seed GatedResMLP ensemble (mixed, multi-step + uncertainty gate)...")
    gated_mixed = train_gated_residual_ensemble(
        TRAIN_MIXED_SCENES, gt_cache, params_analytic, seeds=seeds
    )
    print(
        f"  GatedResMLP (mixed) calibrated tau={gated_mixed['tau']:.4f} "
        f"(train p95 sigma={gated_mixed['train_sigma_p95']:.4f})"
    )

    print("Training 3-seed Closed-Loop State-Reset Velocity MLP (mixed, teacher-forced 1-step)...")
    reset_vel_mixed = train_state_reset_vel_seeds(
        TRAIN_MIXED_SCENES, params_analytic, seeds=seeds
    )
    print(
        f"  StateResetVel collected {reset_vel_mixed[0]['n_active_samples']} active contact steps"
    )

    # Evaluate All Methods on Held-out Splits
    methods = [
        ("naive_pb", "Naive\nPB"),
        ("analytic_fix", "Analytic\nFix"),
        ("calib_slide", "Calib\n(Slide)"),
        ("calib_slide_prior", "Calib\n(Slide+Prior)"),
        ("calib_mixed", "Calib\n(Mixed)"),
        ("resid_analytic", "Analytic+\nResMLP"),
        ("resid_mixed", "Mixed+\nResMLP"),
        ("gated_analytic", "Slide+\nGatedRes"),
        ("gated_mixed", "Mixed+\nGatedRes"),
        ("reset_mixed", "Mixed+\nResetVel"),
    ]

    results = {}
    for split_name, scenes in TEST_SCENES.items():
        results[split_name] = {
            "naive_pb": eval_physics_method(scenes, gt_cache, params_naive),
            "analytic_fix": eval_physics_method(scenes, gt_cache, params_analytic),
            "calib_slide": eval_physics_method(scenes, gt_cache, params_slide),
            "calib_slide_prior": eval_physics_method(scenes, gt_cache, params_slide_prior),
            "calib_mixed": eval_physics_method(scenes, gt_cache, params_mixed),
            "resid_analytic": eval_residual_method(scenes, gt_cache, params_analytic, mlps_analytic),
            "resid_slide": eval_residual_method(scenes, gt_cache, params_slide, mlps_slide),
            "resid_mixed": eval_residual_method(scenes, gt_cache, params_mixed, mlps_mixed),
            "gated_analytic": eval_gated_ensemble(scenes, gt_cache, params_analytic, gated_analytic),
            "gated_mixed": eval_gated_ensemble(scenes, gt_cache, params_analytic, gated_mixed),
            "reset_mixed": eval_state_reset_method(scenes, gt_cache, params_analytic, reset_vel_mixed),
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
    
    print("\n=== GatedResMLP Abstention Diagnostic ===")
    for key, label in [("gated_analytic", "Slide+GatedRes"), ("gated_mixed", "Mixed+GatedRes")]:
        for split_name in ["id_sliding", "ood_impact"]:
            gm = results[split_name][key]["mean"]
            print(
                f"  {label:<15} {split_name:<10} | mean gate alpha={gm['mean_gate_alpha']:.3f} "
                f"| active contact/motion frac={gm['active_mask_frac']:.3f}"
            )

    # Plot 1: Calibration & Residual Transfer Comparison
    # Plot 1: Calibration & Residual Transfer Comparison (reset_mixed kept in table/JSON)
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 8.5,
    })

    BLUE, PLUM = "#2f6f9f", "#9c4a78"
    plot_methods = [m for m in methods if m[0] != "reset_mixed"]
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 4.5))
    x = np.arange(len(plot_methods))
    w = 0.36
    labels = [lbl for _, lbl in plot_methods]

    for ax, metric, ylabel, title in [
        (axes[0], "pos_rmse_cm", "Mean Trajectory Position RMSE (cm)", "Position Error: In-Dist vs. OOD Impact"),
        (axes[1], "rot_rmse_deg", "Mean Trajectory Orientation RMSE (deg)", "Orientation Error: In-Dist vs. OOD Impact"),
    ]:
        id_vals = [results["id_sliding"][k]["mean"][metric] for k, _ in plot_methods]
        id_errs = [results["id_sliding"][k].get("std", {}).get(metric, 0.0) for k, _ in plot_methods]
        ood_vals = [results["ood_impact"][k]["mean"][metric] for k, _ in plot_methods]
        ood_errs = [results["ood_impact"][k].get("std", {}).get(metric, 0.0) for k, _ in plot_methods]

        # Clamp lower error bar at 0 so symlog never stretches into negative values
        id_yerr = [np.minimum(id_vals, id_errs), id_errs]
        ood_yerr = [np.minimum(ood_vals, ood_errs), ood_errs]

        b1 = ax.bar(x - w / 2, id_vals, width=w, yerr=id_yerr, capsize=3, color=BLUE, label="In-Dist (Sliding)")
        b2 = ax.bar(x + w / 2, ood_vals, width=w, yerr=ood_yerr, capsize=3, color=PLUM, label="OOD (Impact)")

        all_v = id_vals + ood_vals
        med_v = max(float(np.median(all_v)), 0.1)
        is_symlog = max(all_v) / med_v > 6.0 and max(all_v) > 8.0
        if is_symlog:
            ax.set_yscale("symlog", linthresh=1.0)
            ax.set_ylim(bottom=0, top=max(v + e for v, e in zip(id_vals + ood_vals, id_errs + ood_errs)) * 2.2)
        else:
            ax.set_ylim(bottom=0, top=max(v + e for v, e in zip(id_vals + ood_vals, id_errs + ood_errs)) * 1.18)

        for split_name, bars, errs in [("id_sliding", b1, id_errs), ("ood_impact", b2, ood_errs)]:
            for (key, _), bar, err in zip(plot_methods, bars, errs):
                h = bar.get_height()
                txt = f"{h:.2f}"
                if metric == "pos_rmse_cm" and key.startswith("gated_"):
                    alpha_val = results[split_name][key]["mean"]["mean_gate_alpha"]
                    txt = f"{h:.2f}\n(α={alpha_val:.2f})"
                ax.annotate(
                    txt,
                    xy=(bar.get_x() + bar.get_width() / 2, h + err),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.8,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")

    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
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
            "slide_prior": {
                "prior": {k: float(v) for k, v in zip(PARAM_NAMES, PRIOR_THETA)},
                "prior_weight": PRIOR_WEIGHT,
                "best_params": params_slide_prior,
                "best_train_obj_cm": loss_slide_prior,
                "param_std_across_starts": std_slide_prior,
                "total_evals": evals_slide_prior,
                "starts": trace_slide_prior,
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
        "gated_residual_ensemble": {
            "slide_only": {
                "tau": gated_analytic["tau"],
                "train_sigma_p95": gated_analytic["train_sigma_p95"],
                "final_train_loss": gated_analytic["final_train_loss"],
            },
            "mixed": {
                "tau": gated_mixed["tau"],
                "train_sigma_p95": gated_mixed["train_sigma_p95"],
                "final_train_loss": gated_mixed["final_train_loss"],
            },
        },
        "state_reset_vel_mlp": {
            "n_active_samples": reset_vel_mixed[0]["n_active_samples"],
            "final_train_mse": {str(sd): reset_vel_mixed[sd]["final_train_mse"] for sd in seeds},
        },
        "test_results": results,
    }
    with open("results/exp2_calibration.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[ok] Done in {time.time() - t0:.1f}s. Saved results/exp2_calibration.json and 2 figures.")


if __name__ == "__main__":
    main()