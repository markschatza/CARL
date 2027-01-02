"""Hoops rim, net, and corner parity tests: CARL vs RocketSim Dunk House mesh."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from carl.gymnasium.torch import CARLTorchVectorEnv
from tests.test_hoops_parity import _park_demoed_cars

try:
    import RocketSim as rs
    from hoops_bot.ball_pred import make_rocketsim_hoops_arena

    _HAS_RS = True
except ImportError:
    rs = None
    _HAS_RS = False


def _run_carl(
    shots: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]],
    steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(shots)
    env = CARLTorchVectorEnv(
        n_sim=n,
        n_blue=1,
        n_orange=1,
        seed=0,
        frameskip=1,
        invert_orange=False,
        normalize=False,
        discrete_actions=True,
        no_touch_timeout_seconds=120.0,
        game_mode="hoops",
    )
    try:
        env.reset()
        _park_demoed_cars(env)
        env.set_ball(
            torch.tensor([s[1] for s in shots], dtype=torch.float32, device=env.device),
            torch.tensor([s[2] for s in shots], dtype=torch.float32, device=env.device),
            torch.zeros((n, 3), dtype=torch.float32, device=env.device),
        )
        acts = torch.zeros((n * 2, 7), dtype=torch.int32, device=env.device)
        trajs = np.zeros((n, steps, 3), dtype=np.float32)
        scored = np.zeros(n, dtype=bool)
        goal_tick = np.full(n, steps, dtype=np.int32)
        for t in range(steps):
            obs, _, term, _, _ = env.step(acts)
            trajs[:, t] = obs.view(n, 2, -1)[:, 0, 0:3].cpu().numpy()
            hit = term.view(n, 2)[:, 0].cpu().numpy()
            newly = hit & (~scored)
            goal_tick[newly] = t
            scored |= hit
        return trajs, scored, goal_tick
    finally:
        env.close()


def _run_rs(
    rs_arena: rs.Arena,
    p0: tuple[float, float, float],
    v0: tuple[float, float, float],
    steps: int,
) -> tuple[np.ndarray, bool]:
    bs = rs.BallState()
    bs.pos = rs.Vec(*p0)
    bs.vel = rs.Vec(*v0)
    bs.ang_vel = rs.Vec(0.0, 0.0, 0.0)
    rs_arena.ball.set_state(bs)
    sc = [False]
    rs_arena.set_goal_score_callback(lambda *a, **k: sc.__setitem__(0, True))
    traj = np.zeros((steps, 3), dtype=np.float32)
    for t in range(steps):
        rs_arena.step(1)
        b = rs_arena.ball.get_state()
        traj[t] = (b.pos.x, b.pos.y, b.pos.z)
    return traj, bool(sc[0])


@unittest.skipUnless(_HAS_RS, "Requires RocketSim and hoops_bot")
class TestHoopsRimParity(unittest.TestCase):
    def test_hoops_net_ramp_and_rim_boundary_parity(self) -> None:
        exact_shots = [
            # Orange sloped outer net ramp hits
            ("net_ramp_z120", (0.0, 1950.0, 120.0), (0.0, 600.0, 0.0)),
            ("net_ramp_z200", (0.0, 1950.0, 200.0), (0.0, 600.0, 0.0)),
            ("net_ramp_z280", (0.0, 1950.0, 280.0), (0.0, 600.0, 0.0)),
            ("net_ramp_z365", (0.0, 1950.0, 365.0), (0.0, 600.0, 0.0)),
            # Blue front rim drops
            ("blue_drop_y-2180", (0.0, -2180.0, 520.0), (0.0, 0.0, -400.0)),
            ("blue_drop_y-2200", (0.0, -2200.0, 520.0), (0.0, 0.0, -400.0)),
            ("blue_drop_y-2220", (0.0, -2220.0, 520.0), (0.0, 0.0, -400.0)),
            ("blue_drop_y-2240", (0.0, -2240.0, 520.0), (0.0, 0.0, -400.0)),
            ("blue_drop_y-2300", (0.0, -2300.0, 520.0), (0.0, 0.0, -400.0)),
        ]
        # Side rim geometry boundary: old analytic RIM_R=755 was ~102 UU too wide
        boundary_shots = [
            ("orange_side_x720", (720.0, 3200.0, 520.0), (0.0, 0.0, -400.0)),
            ("orange_side_x740", (740.0, 3200.0, 520.0), (0.0, 0.0, -400.0)),
            ("orange_side_x760", (760.0, 3200.0, 520.0), (0.0, 0.0, -400.0)),
            ("blue_side_x-720", (-720.0, -3200.0, 520.0), (0.0, 0.0, -400.0)),
            ("blue_side_x-740", (-740.0, -3200.0, 520.0), (0.0, 0.0, -400.0)),
            ("blue_side_x-760", (-760.0, -3200.0, 520.0), (0.0, 0.0, -400.0)),
        ]
        shots = exact_shots + boundary_shots
        steps = 120
        carl_trajs, carl_scored, carl_gtick = _run_carl(shots, steps)
        rs_arena = make_rocketsim_hoops_arena()
        failures: list[str] = []
        for i, (name, p0, v0) in enumerate(shots):
            rs_traj, rs_scored = _run_rs(rs_arena, p0, v0, steps)
            if bool(carl_scored[i]) != rs_scored:
                failures.append(f"{name}: score mismatch RS={rs_scored} CARL={bool(carl_scored[i])}")
                continue
            if i >= len(exact_shots):
                if rs_scored:
                    failures.append(f"{name}: expected boundary shot not to score")
                continue
            stop = int(carl_gtick[i])
            if stop > 0:
                max_err = float(np.linalg.norm(carl_trajs[i, :stop] - rs_traj[:stop], axis=-1).max())
                if max_err > 0.1:
                    failures.append(f"{name}: max_err={max_err:.4f} uu (stop={stop})")
        self.assertEqual(failures, [], "\n".join(failures))

    def test_hoops_corner_and_bevel_parity(self) -> None:
        shots = [
            # Diagonal corners (|x| + |y| = 5782.3535) match exact plane
            ("corner_pp", (2200.0, 2600.0, 500.0), (1500.0, 1500.0, 200.0), 0.1),
            ("corner_mm", (-2200.0, -2600.0, 500.0), (-1500.0, -1500.0, 200.0), 0.1),
            # Floor/ceiling-wall bevel (R = 192): smooth analytic arc vs coarse polygon segments
            ("floor_bevel_side", (2700.0, 0.0, 140.0), (1000.0, 0.0, -100.0), 40.0),
            ("ceil_bevel_side", (2700.0, 0.0, 1680.0), (1000.0, 0.0, 100.0), 20.0),
        ]
        steps = 120
        carl_trajs, carl_scored, _ = _run_carl([(n, p, v) for n, p, v, _ in shots], steps)
        rs_arena = make_rocketsim_hoops_arena()
        failures: list[str] = []
        for i, (name, p0, v0, tol) in enumerate(shots):
            rs_traj, rs_scored = _run_rs(rs_arena, p0, v0, steps)
            if bool(carl_scored[i]) != rs_scored:
                failures.append(f"{name}: score mismatch RS={rs_scored} CARL={bool(carl_scored[i])}")
                continue
            max_err = float(np.linalg.norm(carl_trajs[i] - rs_traj, axis=-1).max())
            if max_err > tol:
                failures.append(f"{name}: max_err={max_err:.4f} uu > {tol}")
        self.assertEqual(failures, [], "\n".join(failures))

    def test_hoops_random_rim_and_net_shots_match_rocketsim(self) -> None:
        rng = np.random.default_rng(42)
        shots: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = []
        for i in range(50):
            x0 = float(rng.uniform(-1400.0, 1400.0))
            y0 = float(rng.uniform(1200.0, 2600.0))
            z0 = float(rng.uniform(150.0, 900.0))
            tx = float(rng.uniform(-780.0, 780.0))
            ty = float(rng.uniform(2100.0, 3400.0))
            tz = float(rng.uniform(250.0, 480.0))
            tf = float(rng.uniform(0.35, 0.75))
            vx = (tx - x0) / tf
            vy = (ty - y0) / tf
            vz = (tz - z0 + 0.5 * 650.0 * tf * tf) / tf
            shots.append((f"orange_{i}", (x0, y0, z0), (vx, vy, vz)))
            shots.append((f"blue_{i}", (-x0, -y0, z0), (-vx, -vy, vz)))

        steps = 150
        carl_trajs, carl_scored, _ = _run_carl(shots, steps)
        rs_arena = make_rocketsim_hoops_arena()
        rs_scored = np.zeros(len(shots), dtype=bool)
        errs_60: list[float] = []
        for i, (_, p0, v0) in enumerate(shots):
            rs_traj, sc = _run_rs(rs_arena, p0, v0, steps)
            rs_scored[i] = sc
            if not carl_scored[i] and not sc:
                errs_60.append(float(np.linalg.norm(carl_trajs[i, 59] - rs_traj[59])))

        # RocketSim's own Orange-vs-Blue BVH noise floor on these shots is ~96.5% goal_agree
        # and ~4.1 uu median error at tick 60.
        goal_agree = float(np.mean(carl_scored == rs_scored))
        self.assertGreaterEqual(goal_agree, 0.93, f"goal_agree={goal_agree:.3f}")
        self.assertLessEqual(
            abs(int(carl_scored.sum()) - int(rs_scored.sum())),
            5,
            f"RS={int(rs_scored.sum())} CARL={int(carl_scored.sum())}",
        )
        self.assertGreater(len(errs_60), 0)
        med_60 = float(np.median(errs_60))
        self.assertLess(med_60, 8.0, f"@60t median err={med_60:.3f} uu")

    def test_hoops_ball_prediction_matches_live_and_rocketsim_on_rim(self) -> None:
        shots: list[tuple[str, tuple[float, float, float], tuple[float, float, float], bool]] = [
            ("net_ramp_z120", (0.0, 1950.0, 120.0), (0.0, 600.0, 0.0), True),
            ("net_ramp_z200", (0.0, 1950.0, 200.0), (0.0, 600.0, 0.0), True),
            ("blue_drop_y-2200", (0.0, -2200.0, 520.0), (0.0, 0.0, -400.0), True),
            ("blue_drop_y-2240", (0.0, -2240.0, 520.0), (0.0, 0.0, -400.0), True),
            ("blue_drop_y-2300", (0.0, -2300.0, 520.0), (0.0, 0.0, -400.0), True),
            ("orange_drop_y2300", (0.0, 2300.0, 520.0), (0.0, 0.0, -400.0), False),
            ("front_rim_high", (0.0, 1800.0, 380.0), (0.0, 1200.0, 420.0), False),
            ("backboard_bank", (0.0, 2200.0, 600.0), (0.0, 1400.0, 150.0), False),
        ]
        n = len(shots)
        ticks = (16, 32, 60, 120, 180)
        env = CARLTorchVectorEnv(
            n_sim=n,
            n_blue=1,
            n_orange=1,
            seed=0,
            frameskip=1,
            invert_orange=False,
            normalize=False,
            ball_prediction=True,
            ball_prediction_ticks=ticks,
            discrete_actions=True,
            no_touch_timeout_seconds=120.0,
            game_mode="hoops",
        )
        try:
            env.reset()
            _park_demoed_cars(env)
            obs0 = env.set_ball(
                torch.tensor([s[1] for s in shots], dtype=torch.float32, device=env.device),
                torch.tensor([s[2] for s in shots], dtype=torch.float32, device=env.device),
                torch.zeros((n, 3), dtype=torch.float32, device=env.device),
            )
            pred_pos = obs0.ball_prediction.view(n, 2, len(ticks), 6)[:, 0, :, 0:3].cpu().numpy().copy()

            acts = torch.zeros((n * 2, 7), dtype=torch.int32, device=env.device)
            scored = np.zeros(n, dtype=bool)
            self_failures: list[str] = []
            for t in range(1, max(ticks) + 1):
                obs, _, term, _, _ = env.step(acts)
                scored |= term.view(n, 2)[:, 0].cpu().numpy()
                if t in ticks:
                    h = ticks.index(t)
                    live = obs.view(n, 2, -1)[:, 0, 0:3].cpu().numpy()
                    for i, (name, _, _, _) in enumerate(shots):
                        if scored[i]:
                            continue
                        err = float(np.linalg.norm(pred_pos[i, h] - live[i]))
                        if err > 0.1:
                            self_failures.append(f"{name}@{t}: bp_vs_live={err:.4f} uu")
            self.assertEqual(self_failures, [], "\n".join(self_failures))
        finally:
            env.close()

        rs_arena = make_rocketsim_hoops_arena()
        rs_failures: list[str] = []
        for i, (name, p0, v0, check_rs) in enumerate(shots):
            if not check_rs:
                continue
            rs_traj, rs_sc = _run_rs(rs_arena, p0, v0, max(ticks))
            if rs_sc:
                continue
            for h, t in enumerate(ticks):
                err = float(np.linalg.norm(pred_pos[i, h] - rs_traj[t - 1]))
                if err > 0.5:
                    rs_failures.append(f"{name}@{t}: bp_vs_rs={err:.4f} uu")
        self.assertEqual(rs_failures, [], "\n".join(rs_failures))


if __name__ == "__main__":
    unittest.main()
