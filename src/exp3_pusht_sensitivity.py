"""
Step 4 (Experiment 3): Closed-Loop PushT (pymunk) Sensitivity & Policy Ranking.
Tests whether undocumented simulator defaults and bugs (Body-vs-Shape zero friction,
zero space damping, and hidden 100 Hz PD gains) alter closed-loop policy performance
and invert policy rankings across 3 architectures x 3 random seeds.
"""

import os
import sys
import json
import time
import platform
import datetime
import importlib.metadata as md

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import gymnasium as gym
import gym_pusht  # noqa: F401 (registers gym_pusht/PushT-v0)
import pymunk
import pyarrow.parquet as pq
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from collections import deque
from scipy.stats import spearmanr, pearsonr
import torch
import torch.nn as nn
os.makedirs("results", exist_ok=True)

GOAL_POSE = np.array([256.0, 256.0, np.pi / 4.0], dtype=np.float32)
MAX_EPISODE_STEPS = 300


# ---------------------------------------------------------------------------
# 1. Controlled pymunk Physics Perturbations
# ---------------------------------------------------------------------------
# Note on pymunk.Space.damping: velocity scales by (damping ** dt) each 10 ms substep.
# Over one 10 Hz action step (0.1 s): 0.0 -> 0% retained (quasi-static dead stop),
# 0.001 -> 50.1% retained (mild tabletop glide), 0.05 -> 74.1% retained (slick glide).
PHYSICS_CONDITIONS = {
    "nominal": {
        "label": "Nominal\n(Default)",
        "shape_friction": 0.0,
        "damping": 0.0,
        "k_p": 100.0,
        "k_v": 20.0,
    },
    "friction_patched": {
        "label": "Friction\nPatched",
        "shape_friction": 0.8,
        "damping": 0.0,
        "k_p": 100.0,
        "k_v": 20.0,
    },
    "mild_inertia": {
        "label": "Mild Inertia\n(d=0.001)",
        "shape_friction": 0.0,
        "damping": 0.001,
        "k_p": 100.0,
        "k_v": 20.0,
    },
    "slick_inertia": {
        "label": "Slick Inertia\n(d=0.05)",
        "shape_friction": 0.0,
        "damping": 0.05,
        "k_p": 100.0,
        "k_v": 20.0,
    },
    "soft_pd": {
        "label": "Soft PD\n(25/10)",
        "shape_friction": 0.0,
        "damping": 0.0,
        "k_p": 25.0,
        "k_v": 10.0,
    },
    "realistic_combo": {
        "label": "Combo\n(Fric+Inert+PD)",
        "shape_friction": 0.8,
        "damping": 0.001,
        "k_p": 70.0,
        "k_v": 16.0,
    },
}


class PushTPhysicsWrapper(gym.Wrapper):
    """Patches pymunk Shape friction, space damping, and PD gains on every episode reset."""

    def __init__(self, env, physics_cfg):
        super().__init__(env)
        self.physics_cfg = dict(physics_cfg)

    def _apply_physics(self):
        u = self.env.unwrapped
        u.damping = float(self.physics_cfg["damping"])
        u.space.damping = float(self.physics_cfg["damping"])
        u.k_p = float(self.physics_cfg["k_p"])
        u.k_v = float(self.physics_cfg["k_v"])

        # Patch actual pymunk.Shape friction (fixes legacy Body.friction no-op bug)
        mu = float(self.physics_cfg["shape_friction"])
        for shape in list(u.agent.shapes) + list(u.block.shapes):
            shape.friction = mu

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._apply_physics()
        return obs, info


def make_pusht_env(condition_name="nominal", max_steps=MAX_EPISODE_STEPS):
    """Create a state-observation PushT environment wrapped with the chosen physics config."""
    cfg = PHYSICS_CONDITIONS[condition_name]
    base_env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="environment_state_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=max_steps,
    )
    return PushTPhysicsWrapper(base_env, cfg)

"""
# ---------------------------------------------------------------------------
# Smoke test used to verify all 6 physics conditions patch cleanly and produce measurably different push responses.
# ---------------------------------------------------------------------------
def smoke_test_physics():
    # Verify all 6 physics conditions patch cleanly and produce measurably different push responses.
    print("Running Block 1 physics smoke test (fixed seed=0, identical 25-step push toward block)...")
    for name in PHYSICS_CONDITIONS:
        env = make_pusht_env(name)
        obs, _ = env.reset(seed=0)
        u = env.unwrapped
        frics = [round(s.friction, 2) for s in list(u.agent.shapes) + list(u.block.shapes)]

        # Apply the exact same deterministic open-loop push across every physics condition
        target = np.array([256.0, 256.0], dtype=np.float32)
        for _ in range(25):
            obs, _, term, trunc, info = env.step(target)
            if term or trunc:
                break

        print(
            f"  {name:<17} | shape_mu={frics} | damp={u.space.damping:<5} "
            f"| PD=({u.k_p:.0f},{u.k_v:.0f}) | block_xy=({obs[2]:.1f}, {obs[3]:.1f}) "
            f"| theta={np.degrees(obs[4]):6.1f} deg"
        )
        env.close()


if __name__ == "__main__":
    smoke_test_physics()
"""


# ---------------------------------------------------------------------------
# 2. Human Demo Loader & 3 Policy Architectures (BC-MLP, Chunk-MLP, Flow-Chunk)
# ---------------------------------------------------------------------------
DATA_PATH = "data/pusht_keypoints.parquet"
CKPT_DIR = "results/pusht_checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)

OBS_DIM = 18          # 2D agent_pos + 16D T-block keypoints
ACT_DIM = 2           # 2D target position in [0, 512]
OBS_HORIZON = 2       # 2-frame history for chunked policies
PRED_HORIZON = 8      # predict 8 future actions (0.8 s at 10 Hz)
EXEC_HORIZON = 4      # execute 4 actions before replanning (receding horizon)
FLOW_STEPS = 10       # Euler integration steps for Flow-Chunk inference
SEEDS = [0, 1, 2]


def obs_to_vec(obs):
    """Concatenate gym-pusht dict obs into 18D vector matching Parquet column order."""
    return np.concatenate(
        [np.asarray(obs["agent_pos"], dtype=np.float32),
         np.asarray(obs["environment_state"], dtype=np.float32)],
        axis=0,
    )

def norm_xy(x):
    """Map [0, 512] workspace coordinates cleanly into [-1, 1]."""
    return (x - 256.0) / 256.0

def denorm_xy(x):
    """Map [-1, 1] network outputs back into [0, 512] action bounds."""
    return np.clip((x + 1.0) * 256.0, 0.0, 512.0)

def load_pusht_dataset(path=DATA_PATH):
    """Load 206 human episodes from Parquet and build boundary-safe windowed training arrays."""
    tbl = pq.read_table(path)
    agent_pos = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
    env_state = np.asarray(tbl["observation.environment_state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
    ep_ids = np.asarray(tbl["episode_index"].to_pylist(), dtype=np.int64)

    states_all = np.concatenate([agent_pos, env_state], axis=1)  # (N, 18)

    # Split cleanly by episode so history and future chunks never cross episode boundaries
    obs1_list, act1_list = [], []
    obs_seq_list, act_chunk_list = [], []

    unique_eps = np.unique(ep_ids)
    for ep in unique_eps:
        idx = np.where(ep_ids == ep)[0]
        s_ep = norm_xy(states_all[idx])   # (T, 18)
        a_ep = norm_xy(actions[idx])      # (T, 2)
        T = len(idx)

        for t in range(T):
            # 1-step pair for reactive BC-MLP
            obs1_list.append(s_ep[t])
            act1_list.append(a_ep[t])

            # 2-step history (pad t=0 with s_ep[0])
            o_hist = [s_ep[max(0, t - k)] for k in range(OBS_HORIZON - 1, -1, -1)]
            obs_seq_list.append(np.concatenate(o_hist, axis=0))  # (36,)

            # 8-step future action chunk (pad past T-1 with final action)
            a_chunk = [a_ep[min(T - 1, t + k)] for k in range(PRED_HORIZON)]
            act_chunk_list.append(np.concatenate(a_chunk, axis=0))  # (16,)

    return {
        "n_episodes": int(len(unique_eps)),
        "n_frames": int(len(states_all)),
        "obs_1": torch.tensor(np.asarray(obs1_list), dtype=torch.float32),
        "act_1": torch.tensor(np.asarray(act1_list), dtype=torch.float32),
        "obs_hist": torch.tensor(np.asarray(obs_seq_list), dtype=torch.float32),
        "act_chunk": torch.tensor(np.asarray(act_chunk_list), dtype=torch.float32),
    }

def _mlp_block(in_dim, hidden, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )


class BCMLPPolicy(nn.Module):
    """Reactive 1-step Behavioral Cloning MLP: s_t (18D) -> a_t (2D)."""
    def __init__(self, hidden=256):
        super().__init__()
        self.net = _mlp_block(OBS_DIM, hidden, ACT_DIM)

    def forward(self, obs_1):
        return self.net(obs_1)


class ChunkMLPPolicy(nn.Module):
    """Receding-horizon Action-Chunking MLP: [s_{t-1}, s_t] (36D) -> 8-step chunk (16D)."""
    def __init__(self, hidden=256):
        super().__init__()
        self.net = _mlp_block(OBS_HORIZON * OBS_DIM, hidden, PRED_HORIZON * ACT_DIM)

    def forward(self, obs_hist):
        return self.net(obs_hist)


class ResBlock(nn.Module):
    """Residual block: adds a shortcut skip connection around two Linear+LayerNorm+SiLU layers."""
    def __init__(self, hidden):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, h):
        return h + self.block(h)


class FlowChunkPolicy(nn.Module):
    """Conditional Flow Matching policy using x1-prediction + Residual MLP."""
    def __init__(self, hidden=256, time_dim=16):
        super().__init__()
        self.chunk_dim = PRED_HORIZON * ACT_DIM
        freqs = torch.exp(torch.linspace(0.0, np.log(10.0), time_dim // 2))
        self.register_buffer("freqs", freqs)

        self.in_x = nn.Linear(self.chunk_dim, hidden)
        self.in_cond = nn.Sequential(
            nn.Linear(OBS_HORIZON * OBS_DIM, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.in_t = nn.Sequential(
            nn.Linear(time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.blocks = nn.Sequential(ResBlock(hidden), ResBlock(hidden), ResBlock(hidden))
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, self.chunk_dim))

    def _time_embed(self, tau):
        angles = 2.0 * np.pi * tau * self.freqs[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, x_tau, tau, obs_hist):
        """Predict clean target action chunk x_1 directly in [-1, 1]."""
        h = self.in_x(x_tau) + self.in_cond(obs_hist) + self.in_t(self._time_embed(tau))
        return self.out(self.blocks(h))

    @torch.no_grad()
    def sample_chunk(self, obs_hist, rng=None, steps=15):
        """Euler integration using exact velocity v = (x1_hat - x_tau) / (1 - tau)."""
        B = obs_hist.shape[0]
        x = torch.randn((B, self.chunk_dim), generator=rng, dtype=obs_hist.dtype)
        dt = 1.0 / steps
        for k in range(steps):
            tau = torch.full((B, 1), k * dt, dtype=obs_hist.dtype)
            x1_hat = torch.clamp(self.forward(x, tau, obs_hist), -1.0, 1.0)
            v = (x1_hat - x) / (1.0 - tau)
            x = x + dt * v
        return x


def train_or_load_policy(arch, seed, dataset, force_retrain=False):
    """Train one (arch, seed) policy on nominal human demos, caching weights to disk."""
    ckpt_path = os.path.join(CKPT_DIR, f"{arch}_seed{seed}.pt")
    torch.manual_seed(seed)
    np.random.seed(seed)

    if arch == "bc_mlp":
        model = BCMLPPolicy()
        X, Y = dataset["obs_1"], dataset["act_1"]
        epochs, lr = 150, 1e-3
    elif arch == "chunk_mlp":
        model = ChunkMLPPolicy()
        X, Y = dataset["obs_hist"], dataset["act_chunk"]
        epochs, lr = 150, 1e-3
    elif arch == "flow_chunk":
        model = FlowChunkPolicy()
        X, Y = dataset["obs_hist"], dataset["act_chunk"]
        epochs, lr = 150, 1.5e-3
    else:
        raise ValueError(arch)

    if os.path.exists(ckpt_path) and not force_retrain:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state"])
        model.eval()
        return model, float(state["final_loss"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = len(X)
    batch_size = 256
    gen = torch.Generator().manual_seed(seed)

    model.train()
    final_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(N, generator=gen)
        epoch_loss, n_batches = 0.0, 0
        for start in range(0, N, batch_size):
            b = perm[start : start + batch_size]
            xb, yb = X[b], Y[b]
            opt.zero_grad()

            if arch == "flow_chunk":
                # x1-prediction conditional flow matching: predict clean chunk yb directly
                x0 = torch.randn(yb.shape, generator=gen)
                tau = torch.rand((len(b), 1), generator=gen)
                x_tau = (1.0 - tau) * x0 + tau * yb
                x1_pred = model(x_tau, tau, xb)
                loss = torch.mean((x1_pred - yb) ** 2)
            else:
                pred = model(xb)
                loss = torch.mean((pred - yb) ** 2)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        sched.step()
        final_loss = epoch_loss / max(n_batches, 1)

    model.eval()
    torch.save({"model_state": model.state_dict(), "final_loss": final_loss}, ckpt_path)
    return model, final_loss


def rollout_policy(env, arch, model, ep_seed):
    """Run one closed-loop episode from fixed ep_seed and return continuous score + binary success."""
    obs, _ = env.reset(seed=int(ep_seed))
    s0 = norm_xy(obs_to_vec(obs))
    obs_buf = deque([s0.copy() for _ in range(OBS_HORIZON)], maxlen=OBS_HORIZON)
    action_queue = deque()
    flow_rng = torch.Generator().manual_seed(100_000 + int(ep_seed))

    max_reward = 0.0
    is_success = False
    steps = 0

    for t in range(MAX_EPISODE_STEPS):
        if arch == "bc_mlp":
            x_t = torch.tensor(obs_buf[-1][None, :], dtype=torch.float32)
            with torch.no_grad():
                act_norm = model(x_t).numpy()[0]
        else:
            if not action_queue:
                x_hist = torch.tensor(np.concatenate(list(obs_buf))[None, :], dtype=torch.float32)
                with torch.no_grad():
                    if arch == "chunk_mlp":
                        chunk_norm = model(x_hist).numpy()[0].reshape(PRED_HORIZON, ACT_DIM)
                    else:
                        chunk_norm = model.sample_chunk(x_hist, rng=flow_rng).numpy()[0].reshape(
                            PRED_HORIZON, ACT_DIM
                        )
                for k in range(EXEC_HORIZON):
                    action_queue.append(chunk_norm[k])
            act_norm = action_queue.popleft()

        action = denorm_xy(act_norm).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        obs_buf.append(norm_xy(obs_to_vec(obs)))

        max_reward = max(max_reward, float(reward))
        if terminated or info.get("is_success", False):
            is_success = True
        steps = t + 1
        if terminated or truncated:
            break

    return {"max_reward": max_reward, "is_success": float(is_success), "steps": steps}

"""
# ---------------------------------------------------------------------------
# Smoke test used to verify all 9 policies train cleanly and produce measurably different push responses.
# ---------------------------------------------------------------------------
def smoke_test_block2():
    # Train all 9 policies (3 architectures x 3 seeds) and run a quick 15-ep nominal sanity check.
    t0 = time.time()
    dataset = load_pusht_dataset()
    print(f"Loaded {dataset['n_episodes']} human episodes ({dataset['n_frames']} frames).")

    archs = ["bc_mlp", "chunk_mlp", "flow_chunk"]
    models = {a: {} for a in archs}
    for arch in archs:
        for sd in SEEDS:
            t1 = time.time()
            mdl, loss_val = train_or_load_policy(arch, sd, dataset, force_retrain=True)
            models[arch][sd] = mdl
            print(f"  [train] {arch:<10} seed={sd} | final_mse={loss_val:.5f} ({time.time() - t1:.1f}s)")

    print("\nQuick 15-episode nominal sanity check (seeds 1000..1014):")
    env = make_pusht_env("nominal")
    for arch in archs:
        scores, succs = [], []
        for sd in SEEDS:
            for ep_seed in range(1000, 1015):
                res = rollout_policy(env, arch, models[arch][sd], ep_seed)
                scores.append(res["max_reward"])
                succs.append(res["is_success"])
        print(
            f"  {arch:<10} | mean max-reward={np.mean(scores):.3f} | success={100.0 * np.mean(succs):5.1f}%"
        )
    env.close()
    print(f"\n[ok] Block 2 done in {time.time() - t0:.1f}s. Checkpoints cached in {CKPT_DIR}/")


if __name__ == "__main__":
    smoke_test_block2()
"""


# ---------------------------------------------------------------------------
# 3. Parallel 100-Episode Evaluation, Bootstrap CIs & SIMPLER Rank Fidelity
# ---------------------------------------------------------------------------
ARCHS = [
    ("bc_mlp", "BC-MLP\n(1-Step)"),
    ("chunk_mlp", "Chunk-MLP\n(MSE Chunk)"),
    ("flow_chunk", "Flow-Chunk\n(Generative)"),
]
EVAL_EPISODE_SEEDS = list(range(1000, 1100))  # 100 fixed initial states (paired eval)
N_BOOTSTRAP = 2000


def _eval_worker(job):
    """Run 100 paired episodes for one (arch, seed, condition) in an isolated CPU worker."""
    arch, seed, cond_name, ckpt_path, ep_seeds = job
    # Avoid OpenMP thread contention across parallel workers on small batch-1 MLPs
    torch.set_num_threads(1)

    if arch == "bc_mlp":
        model = BCMLPPolicy()
    elif arch == "chunk_mlp":
        model = ChunkMLPPolicy()
    elif arch == "flow_chunk":
        model = FlowChunkPolicy()
    else:
        raise ValueError(arch)

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state"])
    model.eval()

    env = make_pusht_env(cond_name)
    rewards = np.zeros(len(ep_seeds), dtype=np.float32)
    successes = np.zeros(len(ep_seeds), dtype=np.float32)
    steps = np.zeros(len(ep_seeds), dtype=np.int32)
    try:
        for i, ep_seed in enumerate(ep_seeds):
            res = rollout_policy(env, arch, model, ep_seed)
            rewards[i] = res["max_reward"]
            successes[i] = res["is_success"]
            steps[i] = res["steps"]
    finally:
        env.close()

    return arch, seed, cond_name, rewards, successes, steps


def paired_bootstrap_ci(vals_seed_by_ep, n_boot=N_BOOTSTRAP, alpha=0.05, rng_seed=42):
    """Paired bootstrap 95% CI over initial states; vals shape = (n_seeds, n_episodes)."""
    vals = np.asarray(vals_seed_by_ep, dtype=np.float64)
    n_eps = vals.shape[1]
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n_eps, size=(n_boot, n_eps))
    # Average over seeds first, then resample the 100 paired initial states
    ep_means = vals.mean(axis=0)
    boot_means = ep_means[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def compute_simpler_metrics(nom_scores, pert_scores):
    """Compute Spearman rho, Pearson r, and SIMPLER MMRV between nominal and perturbed scores."""
    s = np.asarray(nom_scores, dtype=np.float64)
    r = np.asarray(pert_scores, dtype=np.float64)
    m = len(s)

    if np.std(s) < 1e-12 or np.std(r) < 1e-12:
        rho, rho_p, pr, pr_p = None, None, None, None
    else:
        sp_res = spearmanr(s, r)
        pe_res = pearsonr(s, r)
        rho = float(sp_res.statistic)
        rho_p = float(sp_res.pvalue)
        pr = float(pe_res.statistic)
        pr_p = float(pe_res.pvalue)

    # SIMPLER Mean Maximum Rank Violation (Li et al., 2024):
    # Average over policies i of max_j |R_i - R_j| * 1[(S_i - S_j)*(R_i - R_j) < 0]
    violations = []
    for i in range(m):
        max_v = 0.0
        for j in range(m):
            if (s[i] - s[j]) * (r[i] - r[j]) < 0.0:
                max_v = max(max_v, abs(r[i] - r[j]))
        violations.append(max_v)
    mmrv = float(np.mean(violations))

    return {
        "spearman_rho": rho,
        "spearman_p": rho_p,
        "pearson_r": pr,
        "pearson_p": pr_p,
        "mmrv": mmrv,
    }


# ---------------------------------------------------------------------------
# 4. Main Experiment Execution, JSON Logging & Publication Figures
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    arch_keys = [k for k, _ in ARCHS]
    cond_keys = list(PHYSICS_CONDITIONS.keys())

    # 1. Verify / load cached 9 checkpoints (only parses Parquet if a checkpoint is missing)
    missing = [
        (a, sd)
        for a in arch_keys
        for sd in SEEDS
        if not os.path.exists(os.path.join(CKPT_DIR, f"{a}_seed{sd}.pt"))
    ]
    train_losses = {a: {} for a in arch_keys}
    dataset = load_pusht_dataset() if missing else None

    for a in arch_keys:
        for sd in SEEDS:
            ckpt_path = os.path.join(CKPT_DIR, f"{a}_seed{sd}.pt")
            if os.path.exists(ckpt_path):
                state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                train_losses[a][str(sd)] = float(state["final_loss"])
            else:
                _, loss_val = train_or_load_policy(a, sd, dataset, force_retrain=False)
                train_losses[a][str(sd)] = float(loss_val)

    print(f"Loaded all 9 cached policy checkpoints from {CKPT_DIR}/.")

    # 2. Evaluate all 9 policies x 6 physics conditions x 100 paired initial states
    jobs = [
        (a, sd, cond, os.path.join(CKPT_DIR, f"{a}_seed{sd}.pt"), EVAL_EPISODE_SEEDS)
        for cond in cond_keys
        for a in arch_keys
        for sd in SEEDS
    ]
    n_workers = max(1, min(os.cpu_count() or 2, 6))
    print(
        f"Evaluating {len(jobs)} jobs ({len(jobs) * len(EVAL_EPISODE_SEEDS)} total closed-loop "
        f"episodes) across {n_workers} CPU workers..."
    )

    raw_rewards = {c: {a: {} for a in arch_keys} for c in cond_keys}
    raw_success = {c: {a: {} for a in arch_keys} for c in cond_keys}
    raw_steps = {c: {a: {} for a in arch_keys} for c in cond_keys}

    ctx = mp.get_context("spawn")
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for arch, seed, cond_name, rew, succ, stp in ex.map(_eval_worker, jobs):
            raw_rewards[cond_name][arch][seed] = rew
            raw_success[cond_name][arch][seed] = succ
            raw_steps[cond_name][arch][seed] = stp
            done_cnt += 1
            if done_cnt % 9 == 0 or done_cnt == len(jobs):
                print(f"  Progress: {done_cnt}/{len(jobs)} policy-condition blocks ({time.time() - t0:.1f}s)")

    # 3. Aggregate seed means, seed SDs, and 95% paired bootstrap CIs
    summary = {}
    for cond in cond_keys:
        summary[cond] = {}
        for a in arch_keys:
            r_mat = np.stack([raw_rewards[cond][a][sd] for sd in SEEDS], axis=0)  # (3, 100)
            s_mat = np.stack([raw_success[cond][a][sd] for sd in SEEDS], axis=0)  # (3, 100)
            t_mat = np.stack([raw_steps[cond][a][sd] for sd in SEEDS], axis=0)

            r_seed_means = r_mat.mean(axis=1)
            s_seed_means = s_mat.mean(axis=1)
            r_lo, r_hi = paired_bootstrap_ci(r_mat, rng_seed=100 + cond_keys.index(cond))
            s_lo, s_hi = paired_bootstrap_ci(s_mat, rng_seed=200 + cond_keys.index(cond))

            summary[cond][a] = {
                "max_reward_mean": float(r_seed_means.mean()),
                "max_reward_seed_std": float(r_seed_means.std(ddof=1)),
                "max_reward_ci95": [r_lo, r_hi],
                "success_rate_mean": float(s_seed_means.mean()),
                "success_rate_seed_std": float(s_seed_means.std(ddof=1)),
                "success_rate_ci95": [s_lo, s_hi],
                "mean_steps": float(t_mat.mean()),
                "per_seed": {
                    str(sd): {
                        "max_reward_mean": float(r_mat[idx].mean()),
                        "success_rate_mean": float(s_mat[idx].mean()),
                        "mean_steps": float(t_mat[idx].mean()),
                    }
                    for idx, sd in enumerate(SEEDS)
                },
            }

    # 4. SIMPLER Policy-Ranking Fidelity across all 9 individual (arch, seed) policies
    policy_ids = [(a, sd) for a in arch_keys for sd in SEEDS]
    nom_rew_vec = [summary["nominal"][a]["per_seed"][str(sd)]["max_reward_mean"] for a, sd in policy_ids]
    nom_suc_vec = [summary["nominal"][a]["per_seed"][str(sd)]["success_rate_mean"] for a, sd in policy_ids]

    ranking_fidelity = {}
    for cond in cond_keys:
        if cond == "nominal":
            continue
        pert_rew_vec = [summary[cond][a]["per_seed"][str(sd)]["max_reward_mean"] for a, sd in policy_ids]
        pert_suc_vec = [summary[cond][a]["per_seed"][str(sd)]["success_rate_mean"] for a, sd in policy_ids]
        ranking_fidelity[cond] = {
            "max_reward": compute_simpler_metrics(nom_rew_vec, pert_rew_vec),
            "success_rate": compute_simpler_metrics(nom_suc_vec, pert_suc_vec),
        }

    # 5. Print Clean Terminal Summary Tables
    print("\n=== Closed-Loop PushT Physics Sensitivity (100 Paired Episodes x 3 Seeds) ===")
    header = f"  {'Condition':<17} | {'BC-MLP (Rew / Succ%)':<22} | {'Chunk-MLP (Rew / Succ%)':<24} | {'Flow-Chunk (Rew / Succ%)':<24}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for cond in cond_keys:
        row = [f"  {cond:<17}"]
        for a in arch_keys:
            m = summary[cond][a]
            cell = f"{m['max_reward_mean']:.3f} / {100.0 * m['success_rate_mean']:5.1f}%"
            row.append(f"{cell:<22}" if a == "bc_mlp" else f"{cell:<24}")
        print(" | ".join(row))

    print("\n=== SIMPLER Policy-Ranking Fidelity vs. Nominal (All 9 Policies) ===")
    print(f"  {'Condition':<17} | {'Rew rho':<8} | {'Rew r':<8} | {'Rew MMRV':<9} | {'Succ rho':<9} | {'Succ MMRV':<9}")
    print("  " + "-" * 74)
    for cond, rf in ranking_fidelity.items():
        rm, sm = rf["max_reward"], rf["success_rate"]
        def _fmt(v):
            return "  N/A   " if v is None else f"{v:8.3f}"
        print(
            f"  {cond:<17} | {_fmt(rm['spearman_rho'])} | {_fmt(rm['pearson_r'])} "
            f"| {rm['mmrv']:9.4f} | {_fmt(sm['spearman_rho'])} | {sm['mmrv']:9.4f}"
        )

    # 6. Plot Figure 5: Continuous Score & Binary Success Rate across Physics Conditions
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 8.5,
    })

    COLORS = {"bc_mlp": "#7a8b99", "chunk_mlp": "#2f6f9f", "flow_chunk": "#9c4a78"}
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.4))
    x = np.arange(len(cond_keys))
    w = 0.26
    cond_labels = [PHYSICS_CONDITIONS[c]["label"] for c in cond_keys]

    for ax, key_mean, key_ci, scale, ylabel, title, ylim_top in [
        (axes[0], "max_reward_mean", "max_reward_ci95", 1.0,
         "Mean Max-Reward (Continuous Coverage Score)", "PushT Coverage Score Across pymunk Physics Shifts", 1.13),
        (axes[1], "success_rate_mean", "success_rate_ci95", 100.0,
         "Task Success Rate (% reaching >=95% overlap)", "PushT Binary Success Rate Across pymunk Physics Shifts", 105.0),
    ]:
        for idx, (arch_k, arch_lbl) in enumerate(ARCHS):
            means = np.array([summary[c][arch_k][key_mean] * scale for c in cond_keys])
            los = np.array([summary[c][arch_k][key_ci][0] * scale for c in cond_keys])
            his = np.array([summary[c][arch_k][key_ci][1] * scale for c in cond_keys])
            yerr = [np.maximum(0.0, means - los), np.maximum(0.0, his - means)]

            offset = (idx - 1) * w
            bars = ax.bar(
                x + offset, means, width=w, yerr=yerr, capsize=2.5,
                color=COLORS[arch_k], label=arch_lbl.replace("\n", " "),
            )
            for bar, err_hi in zip(bars, yerr[1]):
                h = bar.get_height()
                txt = f"{h:.2f}" if scale == 1.0 else f"{h:.0f}%"
                ax.annotate(
                    txt,
                    xy=(bar.get_x() + bar.get_width() / 2.0, h + err_hi),
                    xytext=(0, 2.5),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.5,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(cond_labels, fontsize=7.8)
        ax.set_ylim(0.0, ylim_top)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")

    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig("results/fig5_pusht_physics_sensitivity.png", dpi=150)
    plt.close()

    # 7. Plot Figure 6: Delta Sensitivity Heatmap & All-9-Policy Cross-Physics Stability
    pert_keys = [c for c in cond_keys if c != "nominal"]
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.3), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Left panel: Delta max-reward heatmap vs. Nominal (annotated with delta score & delta succ%)
    delta_rew = np.zeros((len(ARCHS), len(pert_keys)))
    delta_suc = np.zeros((len(ARCHS), len(pert_keys)))
    for i, (a, _) in enumerate(ARCHS):
        nom_r = summary["nominal"][a]["max_reward_mean"]
        nom_s = summary["nominal"][a]["success_rate_mean"]
        for j, c in enumerate(pert_keys):
            delta_rew[i, j] = summary[c][a]["max_reward_mean"] - nom_r
            delta_suc[i, j] = 100.0 * (summary[c][a]["success_rate_mean"] - nom_s)

    vmax = max(float(np.max(np.abs(delta_rew))), 0.15)
    im = axes[0].imshow(delta_rew, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    axes[0].set_xticks(np.arange(len(pert_keys)))
    axes[0].set_xticklabels([PHYSICS_CONDITIONS[c]["label"] for c in pert_keys], fontsize=7.5)
    axes[0].set_yticks(np.arange(len(ARCHS)))
    axes[0].set_yticklabels([lbl.replace("\n", " ") for _, lbl in ARCHS], fontsize=8)
    axes[0].grid(False)
    for i in range(len(ARCHS)):
        for j in range(len(pert_keys)):
            val_r, val_s = delta_rew[i, j], delta_suc[i, j]
            txt_color = "white" if abs(val_r) > 0.55 * vmax else "#111111"
            axes[0].text(
                j, i, f"{val_r:+.2f}\n({val_s:+.0f}%)",
                ha="center", va="center", color=txt_color, fontsize=7.5, fontweight="bold",
            )
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label("Δ Mean Max-Reward vs. Nominal", fontsize=8)
    axes[0].set_title("Sensitivity Shift vs. Nominal (Δ Score & Δ Succ%)", loc="left")

    # Right panel: Individual 9-policy profile lines across all 6 conditions + Spearman rho
    ax = axes[1]
    cx = np.arange(len(cond_keys))
    for a, arch_lbl in ARCHS:
        for sd in SEEDS:
            ys = [summary[c][a]["per_seed"][str(sd)]["max_reward_mean"] for c in cond_keys]
            ax.plot(cx, ys, color=COLORS[a], alpha=0.35, lw=1.2, marker="o", ms=3.5)
        mean_ys = [summary[c][a]["max_reward_mean"] for c in cond_keys]
        ax.plot(
            cx, mean_ys, color=COLORS[a], lw=2.5, marker="s", ms=5.5,
            label=arch_lbl.replace("\n", " "),
        )

    xtick_lbls = []
    for c in cond_keys:
        base = PHYSICS_CONDITIONS[c]["label"]
        if c == "nominal":
            xtick_lbls.append(base + "\n(ref)")
        else:
            rho = ranking_fidelity[c]["max_reward"]["spearman_rho"]
            mmrv = ranking_fidelity[c]["max_reward"]["mmrv"]
            rho_s = "N/A" if rho is None else f"{rho:.2f}"
            xtick_lbls.append(f"{base}\nρ={rho_s}, V={mmrv:.2f}")

    ax.set_xticks(cx)
    ax.set_xticklabels(xtick_lbls, fontsize=7.2)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Policy Mean Max-Reward (100 Paired Episodes)")
    ax.set_title("Cross-Physics Policy Ranking Fidelity (All 9 Seeds; V=MMRV)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    plt.tight_layout()
    plt.savefig("results/fig6_pusht_ranking_fidelity.png", dpi=150)
    plt.close()

    # 8. Save Full Reproducibility JSON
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
            "packages": {
                p: _ver(p)
                for p in ["gymnasium", "gym-pusht", "pymunk", "torch", "numpy", "scipy", "pyarrow", "matplotlib"]
            },
        },
        "config": {
            "seeds": SEEDS,
            "n_eval_episodes": len(EVAL_EPISODE_SEEDS),
            "eval_seed_range": [EVAL_EPISODE_SEEDS[0], EVAL_EPISODE_SEEDS[-1]],
            "max_episode_steps": MAX_EPISODE_STEPS,
            "obs_horizon": OBS_HORIZON,
            "pred_horizon": PRED_HORIZON,
            "exec_horizon": EXEC_HORIZON,
            "n_bootstrap": N_BOOTSTRAP,
        },
        "physics_conditions": PHYSICS_CONDITIONS,
        "train_final_mse": train_losses,
        "results": summary,
        "simpler_ranking_fidelity": ranking_fidelity,
    }
    with open("results/exp3_pusht_sensitivity.json", "w") as f:
        json.dump(report, f, indent=2)

    print(
        f"\n[ok] Done in {time.time() - t0:.1f}s. Saved results/exp3_pusht_sensitivity.json, "
        "fig5_pusht_physics_sensitivity.png, and fig6_pusht_ranking_fidelity.png."
    )


if __name__ == "__main__":
    main()