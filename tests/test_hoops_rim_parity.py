"""Hoops rim, net, and corner parity tests: CARL vs RocketSim Dunk House mesh."""

from __future__ import annotations

import math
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
            # Diagonal corners (|x| + |y| = 5782.3535)
            ("corner_pp", (2200.0, 2600.0, 500.0), (1500.0, 1500.0, 200.0), 0.1),
            ("corner_mm", (-2200.0, -2600.0, 500.0), (-1500.0, -1500.0, 200.0), 0.1),
            # Exact Dunk House floor/ceiling polygon bevels (mesh_4..11)
            ("floor_bevel_side", (2700.0, 0.0, 140.0), (1000.0, 0.0, -100.0), 0.1),
            ("ceil_bevel_side", (2700.0, 0.0, 1680.0), (1000.0, 0.0, 100.0), 0.1),
            # Vertical wall-to-corner fillets (mesh_8..11)
            ("corner_fillet_side", (2500.0, 2600.0, 500.0), (1400.0, 1000.0, 0.0), 0.1),
            ("corner_fillet_back", (2200.0, 3000.0, 500.0), (900.0, 1400.0, 0.0), 0.1),
            # Fast backwall hit reaching mesh_7 seam at z~1175
            ("backwall_seam_z1175", (0.0, 3000.0, 1100.0), (200.0, 2000.0, 300.0), 0.1),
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

    def test_hoops_ground_pop_extra_impulse_parity(self) -> None:
        s2 = math.sqrt(0.5)
        cases = [
            # (label, game_mode, cpos, cvel, rot_mat, bpos, bvel)
            ("hoops_ground", "hoops", [0.0, 0.0, 17.0], [0.0, 1400.0, 0.0],
             ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), [0.0, 120.0, 77.0], [0.0, 0.0, 0.0]),
            ("hoops_air", "hoops", [0.0, 0.0, 500.0], [0.0, 1400.0, 0.0],
             ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), [0.0, 120.0, 560.0], [0.0, 0.0, 0.0]),
            ("hoops_wall_up0", "hoops", [2949.67, 0.0, 500.0], [0.0, 0.0, 1400.0],
             ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)), [2899.67, 0.0, 610.0], [0.0, 0.0, 0.0]),
            ("hoops_bevel_up_gt_01", "hoops", [2880.0, 0.0, 50.0], [0.0, 1400.0, 0.0],
             ((0.0, 1.0, 0.0), (-s2, 0.0, -s2), (-s2, 0.0, s2)), [2840.0, 120.0, 110.0], [0.0, 0.0, 0.0]),
            ("soccar_ground", "soccar", [0.0, 0.0, 17.0], [0.0, 1400.0, 0.0],
             ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), [0.0, 120.0, 77.0], [0.0, 0.0, 0.0]),
        ]
        for label, mode, cpos, cvel, rot, bpos, bvel in cases:
            with self.subTest(case=label):
                fwd, right, up = rot
                # Convert orthonormal rotation matrix to (x, y, z, w) quaternion
                m = np.array([[fwd[0], right[0], up[0]], [fwd[1], right[1], up[1]], [fwd[2], right[2], up[2]]], dtype=np.float64)
                tr = m[0, 0] + m[1, 1] + m[2, 2]
                if tr > 0:
                    qw = math.sqrt(tr + 1.0) * 0.5
                    s = 0.25 / qw
                    qx, qy, qz = (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s
                elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
                    qx = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 0.5
                    s = 0.25 / qx
                    qw, qy, qz = (m[2, 1] - m[1, 2]) * s, (m[0, 1] + m[1, 0]) * s, (m[0, 2] + m[2, 0]) * s
                elif m[1, 1] > m[2, 2]:
                    qy = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 0.5
                    s = 0.25 / qy
                    qw, qx, qz = (m[0, 2] - m[2, 0]) * s, (m[0, 1] + m[1, 0]) * s, (m[1, 2] + m[2, 1]) * s
                else:
                    qz = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 0.5
                    s = 0.25 / qz
                    qw, qx, qy = (m[1, 0] - m[0, 1]) * s, (m[0, 2] + m[2, 0]) * s, (m[1, 2] + m[2, 1]) * s

                env = CARLTorchVectorEnv(
                    n_sim=1, n_blue=1, n_orange=1, seed=0, frameskip=1,
                    invert_orange=False, normalize=False, discrete_actions=False,
                    no_touch_timeout_seconds=120.0, game_mode=mode,
                )
                try:
                    env.reset()
                    env.set_car(
                        torch.tensor([[cpos, [-2000.0, -2000.0, 17.0]]], device=env.device, dtype=torch.float32),
                        torch.tensor([[[qx, qy, qz, qw], [0.0, 0.0, 0.0, 1.0]]], device=env.device, dtype=torch.float32),
                        torch.tensor([[cvel, [0.0, 0.0, 0.0]]], device=env.device, dtype=torch.float32),
                        torch.zeros((1, 2, 3), device=env.device),
                        torch.tensor([[False, True]], device=env.device),
                    )
                    env.set_ball(
                        torch.tensor([bpos], device=env.device, dtype=torch.float32),
                        torch.tensor([bvel], device=env.device, dtype=torch.float32),
                        torch.zeros((1, 3), device=env.device),
                    )
                    obs, *_ = env.step(torch.zeros((2, 7), device=env.device, dtype=torch.float32))
                    cv = obs[0, 3:6].cpu().numpy()
                finally:
                    env.close()

                _ = make_rocketsim_hoops_arena()
                ra = rs.Arena(rs.GameMode.HOOPS if mode == "hoops" else rs.GameMode.THE_VOID, tick_rate=120.0)
                rc0 = ra.add_car(rs.Team.BLUE, rs.CarConfig(rs.CarConfig.OCTANE))
                cs = rc0.get_state()
                cs.pos = rs.Vec(*cpos)
                cs.vel = rs.Vec(*cvel)
                cs.rot_mat = rs.RotMat(rs.Vec(*fwd), rs.Vec(*right), rs.Vec(*up))
                rc0.set_state(cs)
                bs = rs.BallState()
                bs.pos = rs.Vec(*bpos)
                bs.vel = rs.Vec(*bvel)
                bs.ang_vel = rs.Vec(0.0, 0.0, 0.0)
                ra.ball.set_state(bs)
                ra.step(1)
                rb = ra.ball.get_state()
                rv = np.array([rb.vel.x, rb.vel.y, rb.vel.z])
                vel_err = float(np.linalg.norm(cv - rv))
                # Allow modest Bullet suspension/normal tolerance; ground-pop bug was ~125 uu/s
                self.assertLess(vel_err, 25.0, f"{label}: CARL={cv} RS={rv} err={vel_err:.2f}")

    def test_hoops_coupled_floor_and_net_pinch_parity(self) -> None:
        scenarios = [
            (
                "floor_and_net_pinch",
                [0.0, 1850.0, 17.0],
                [0.0, 1400.0, 0.0],
                math.pi / 2,
                [0.0, 2040.0, 98.4],
                [0.0, 200.0, 0.0],
                45.0,
            ),
            (
                "mid_ramp_net_pinch",
                [0.0, 1880.0, 180.0],
                [0.0, 1500.0, 0.0],
                math.pi / 2,
                [0.0, 2060.0, 200.0],
                [0.0, 300.0, 0.0],
                30.0,
            ),
        ]
        for name, cpos, cvel, yaw, bpos, bvel, max_pos_err in scenarios:
            with self.subTest(scenario=name):
                env = CARLTorchVectorEnv(
                    n_sim=1,
                    n_blue=1,
                    n_orange=1,
                    seed=0,
                    frameskip=1,
                    invert_orange=False,
                    normalize=False,
                    discrete_actions=False,
                    no_touch_timeout_seconds=120.0,
                    game_mode="hoops",
                )
                try:
                    env.reset()
                    cp = torch.tensor([[cpos, [-2000.0, -2000.0, 17.0]]], device=env.device, dtype=torch.float32)
                    cr = torch.tensor(
                        [[[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], [0.0, 0.0, 0.0, 1.0]]],
                        device=env.device,
                        dtype=torch.float32,
                    )
                    cv = torch.tensor([[cvel, [0.0, 0.0, 0.0]]], device=env.device, dtype=torch.float32)
                    env.set_car(
                        cp,
                        cr,
                        cv,
                        torch.zeros((1, 2, 3), device=env.device),
                        torch.tensor([[False, True]], device=env.device),
                        boost=torch.tensor([[100.0, 0.0]], device=env.device),
                    )
                    env.set_ball(
                        torch.tensor([bpos], device=env.device),
                        torch.tensor([bvel], device=env.device),
                        torch.zeros((1, 3), device=env.device),
                    )
                    ra = make_rocketsim_hoops_arena()
                    rc0 = ra.add_car(rs.Team.BLUE, rs.CarConfig(rs.CarConfig.OCTANE))
                    cs = rc0.get_state()
                    cs.pos = rs.Vec(*cpos)
                    cs.vel = rs.Vec(*cvel)
                    cs.boost = 100.0
                    cs.rot_mat = rs.RotMat(
                        rs.Vec(math.cos(yaw), math.sin(yaw), 0.0),
                        rs.Vec(-math.sin(yaw), math.cos(yaw), 0.0),
                        rs.Vec(0.0, 0.0, 1.0),
                    )
                    rc0.set_state(cs)
                    bs = rs.BallState()
                    bs.pos = rs.Vec(*bpos)
                    bs.vel = rs.Vec(*bvel)
                    bs.ang_vel = rs.Vec(0.0, 0.0, 0.0)
                    ra.ball.set_state(bs)
                    act = torch.tensor([[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], [0.0] * 7], device=env.device)
                    rctrl = rs.CarControls()
                    rctrl.throttle = 1.0
                    rctrl.boost = True
                    for _ in range(30):
                        rc0.set_controls(rctrl)
                        obs, *_ = env.step(act)
                        ra.step(1)
                    cb = obs[0, 0:3].cpu().numpy()
                    rb = ra.ball.get_state()
                    pe = float(np.linalg.norm(cb - np.array([rb.pos.x, rb.pos.y, rb.pos.z])))
                    self.assertLess(pe, max_pos_err, f"{name}: pos_err={pe:.2f} uu")
                finally:
                    env.close()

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
        # Single-cell padded grid order shifts a few BVH-sensitive rim bounces slightly vs 27-cell sort.
        self.assertLess(med_60, 10.0, f"@60t median err={med_60:.3f} uu")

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
