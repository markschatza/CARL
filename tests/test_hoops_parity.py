"""Comprehensive Hoops (Dunk House) API, physics, and RocketSim parity tests."""

import math
import os
from pathlib import Path
import unittest

import numpy as np
import torch

import carl
from carl.gymnasium.torch import CARLTorchVectorEnv

try:
    import RocketSim as rs
except ImportError:
    rs = None

HOOPS_MESH_ROOT = Path(
    os.environ.get("RS_COLLISION_MESHES", "/home/marks/git/hoops-bot/data/collision_meshes")
)
SSL_SHARD_PATH = Path(
    os.environ.get(
        "HOOPS_SSL_SHARD",
        "/home/marks/git/hoops-bot/data/processed/v2/val/shard_0000.npz",
    )
)
HAS_ROCKETSIM_HOOPS = rs is not None and (HOOPS_MESH_ROOT / "hoops").is_dir()

_RS_INITIALIZED = False


def _ensure_rocketsim():
    global _RS_INITIALIZED
    if not HAS_ROCKETSIM_HOOPS:
        raise unittest.SkipTest("RocketSim with hoops/*.cmf meshes is not available")
    if not _RS_INITIALIZED:
        try:
            rs.init(str(HOOPS_MESH_ROOT))
        except RuntimeError as exc:
            if "already inited" not in str(exc).lower():
                raise
        _RS_INITIALIZED = True


def _park_demoed_cars(env: CARLTorchVectorEnv):
    n_sim = env.n_sim
    n_cars = env.n_cars
    car_pos = torch.zeros((n_sim, n_cars, 3), device=env.device, dtype=torch.float32)
    for c in range(n_cars):
        car_pos[:, c, 0] = 2000.0 if c % 2 == 0 else -2000.0
        car_pos[:, c, 1] = 0.0
        car_pos[:, c, 2] = 17.0
    car_rot = torch.tensor(
        [0.0, 0.0, 0.0, 1.0], device=env.device, dtype=torch.float32
    ).view(1, 1, 4).repeat(n_sim, n_cars, 1)
    zeros = torch.zeros((n_sim, n_cars, 3), device=env.device, dtype=torch.float32)
    demoed = torch.ones((n_sim, n_cars), device=env.device, dtype=torch.bool)
    env.set_car(car_pos, car_rot, zeros, zeros, demoed)


class HoopsAPITests(unittest.TestCase):
    """Tests that do not require RocketSim and verify Hoops API & invariants."""

    def test_constants_and_mode_validation(self):
        self.assertEqual(carl.GAME_MODE_SOCCAR, 0)
        self.assertEqual(carl.GAME_MODE_HOOPS, 1)
        self.assertEqual(carl.HOOPS_NUM_BOOST_PADS, 20)
        self.assertEqual(carl.HOOPS_OBS_BOOST_PADS, 40)
        self.assertEqual(len(carl.HOOPS_BOOST_PAD_POSITIONS), 20)
        self.assertAlmostEqual(carl.HOOPS_BALL_RADIUS, 96.3831, places=4)
        self.assertAlmostEqual(carl.HOOPS_BALL_KICKOFF_Z, 93.15, places=4)

        with self.assertRaises(ValueError):
            CARLTorchVectorEnv(2, 2, 2, seed=0, game_mode="dropshot")
        with self.assertRaises(ValueError):
            CARLTorchVectorEnv(2, 2, 2, seed=0, game_mode=99)
        with self.assertRaises(ValueError):
            CARLTorchVectorEnv(
                2, 2, 2, seed=0, game_mode="hoops", ball_prediction=True,
                ball_prediction_ticks=(30, 60, 60, 240, 360),
            )
        with self.assertRaises(ValueError):
            CARLTorchVectorEnv(
                2, 2, 2, seed=0, game_mode="hoops", ball_prediction=True,
                ball_prediction_ticks=(30, 60, 120),
            )

    def test_obs_shapes_views_orange_symmetry_and_custom_horizons(self):
        horizons = (30, 60, 120, 240, 360)
        env = CARLTorchVectorEnv(
            n_sim=4,
            n_blue=2,
            n_orange=2,
            seed=42,
            frameskip=8,
            invert_orange=True,
            normalize=True,
            previous_controls=True,
            boost_pad_timers=True,
            ball_prediction=True,
            ball_prediction_ticks=horizons,
            discrete_actions=True,
            game_mode="hoops",
        )
        self.addCleanup(env.close)

        self.assertEqual(env.game_mode, "hoops")
        self.assertEqual(env.num_boost_pads, 20)
        self.assertEqual(env.ball_prediction_ticks, horizons)
        # 2v2 Hoops: 9 + 4*21 + 2*20 + 6 + 3*6 + 6 + 2 + 5 = 170; +8 prev +30 ball_pred = 208
        self.assertEqual(env._env.obs_dim, 178)
        self.assertEqual(env.single_observation_space.shape, (208,))

        obs = env.reset()
        self.assertEqual(obs.shape, (16, 208))
        self.assertEqual(obs.n_boost_pads, 20)
        self.assertEqual(obs.boost_pad_active.shape, (16, 20))
        self.assertEqual(obs.boost_pad_distance.shape, (16, 20))
        self.assertEqual(obs.ego_controller.shape, (16, carl.OBS_EGO_CONTROLLER))
        self.assertEqual(obs.ego_previous_controls.shape, (16, carl.OBS_PREVIOUS_CONTROLS))
        self.assertEqual(obs.ball_prediction.shape, (16, 5, 6))
        self.assertEqual(env.action_mask(obs).shape, (16, carl.ACTION_LOGITS))

        # Orange ball & ball_prediction invert X/Y and keep Z.
        obs_b = env.set_ball(
            torch.tensor([[300.0, -500.0, 600.0]] * 4, device=env.device),
            torch.tensor([[900.0, 1200.0, 300.0]] * 4, device=env.device),
            torch.zeros((4, 3), device=env.device),
        )
        bp = obs_b.ball_prediction.view(4, 4, 5, 6)
        torch.testing.assert_close(bp[:, 2, :, 0:2], -bp[:, 0, :, 0:2], rtol=0, atol=1e-6)
        torch.testing.assert_close(bp[:, 2, :, 2], bp[:, 0, :, 2], rtol=0, atol=1e-6)
        torch.testing.assert_close(bp[:, 2, :, 3:5], -bp[:, 0, :, 3:5], rtol=0, atol=1e-6)
        torch.testing.assert_close(bp[:, 2, :, 5], bp[:, 0, :, 5], rtol=0, atol=1e-6)

        # Verify self-consistency of custom tick horizons (30, 60, 120, 240, 360)
        # against stepping CARL Hoops tick-by-tick!
        env_raw = CARLTorchVectorEnv(
            n_sim=4,
            n_blue=1,
            n_orange=1,
            seed=99,
            frameskip=1,
            invert_orange=False,
            normalize=False,
            ball_prediction=True,
            ball_prediction_ticks=horizons,
            discrete_actions=True,
            no_touch_timeout_seconds=120.0,
            game_mode="hoops",
        )
        self.addCleanup(env_raw.close)
        env_raw.reset()
        _park_demoed_cars(env_raw)
        obs0 = env_raw.set_ball(
            torch.tensor(
                [
                    [0.0, 200.0, 800.0],
                    [2000.0, 1500.0, 600.0],
                    [0.0, 1900.0, 420.0],   # hits rim!
                    [-500.0, -2400.0, 500.0],  # hits blue rim/backboard!
                ],
                device=env_raw.device,
            ),
            torch.tensor(
                [
                    [400.0, -300.0, 500.0],
                    [1500.0, 1200.0, 200.0],
                    [0.0, 1400.0, 50.0],
                    [200.0, -1100.0, -100.0],
                ],
                device=env_raw.device,
            ),
            torch.zeros((4, 3), device=env_raw.device),
        )
        pred0 = obs0.ball_prediction.view(4, 2, 5, 6)[:, 0].clone()
        zact = torch.zeros((8, 7), device=env_raw.device, dtype=torch.int32)
        scored = torch.zeros(4, dtype=torch.bool, device=env_raw.device)
        for tick in range(1, 361):
            o, _, term, _, _ = env_raw.step(zact)
            scored |= term.view(4, 2)[:, 0]
            if tick in horizons:
                k = horizons.index(tick)
                alive = ~scored
                if alive.any():
                    actual = o.view(4, 2, -1)[alive, 0, :6]
                    torch.testing.assert_close(pred0[alive, k], actual, rtol=1e-4, atol=1e-2)

    def test_hoops_2v2_replay_round_trip(self):
        src = CARLTorchVectorEnv(
            4, 2, 2, seed=101, frameskip=8, discrete_actions=True,
            normalize=True, invert_orange=True, game_mode="hoops",
        )
        dst = CARLTorchVectorEnv(
            4, 2, 2, seed=202, frameskip=8, discrete_actions=True,
            normalize=True, invert_orange=True, game_mode="hoops",
        )
        self.addCleanup(src.close)
        self.addCleanup(dst.close)
        src.reset()
        dst.reset()

        take = torch.tensor([3, 1], device=src.device, dtype=torch.int64)
        put = torch.tensor([0, 2], device=src.device, dtype=torch.int64)
        neutral = torch.tensor([0, 0, 2, 0, 1, 0, 0], dtype=torch.int32, device=src.device)
        acts = neutral.view(1, 1, 7).expand(4, 4, 7).reshape(16, 7).contiguous()

        # Step 2 frames (16 ticks -> mid-tip-off!) then snapshot & restore!
        for _ in range(2):
            src.step(acts)
        tape = torch.zeros((2, carl.REPLAY_2V2_WORDS), dtype=torch.int32, device=src.device)
        src._env.capture_replay_2v2(take, tape)
        dst._env.restore_replay_2v2(put, tape)

        # Advance 6 more frames (past tip-off launch at tick 33) and verify bit-exact match!
        for _ in range(6):
            so = src.step(acts)[0].view(4, 4, -1)[take]
            do = dst.step(acts)[0].view(4, 4, -1)[put]
            torch.testing.assert_close(so, do, rtol=0, atol=0)

    def test_hoops_ball_pred_cache_exact_parity_and_invalidation(self):
        horizons = (32, 64, 120, 240, 360)
        n_sim = 8
        cached = CARLTorchVectorEnv(
            n_sim=n_sim, n_blue=1, n_orange=1, seed=77, frameskip=8,
            invert_orange=True, normalize=False, ball_prediction=True,
            ball_prediction_ticks=horizons, discrete_actions=False,
            no_touch_timeout_seconds=120.0, game_mode="hoops",
        )
        uncached = CARLTorchVectorEnv(
            n_sim=n_sim, n_blue=1, n_orange=1, seed=77, frameskip=8,
            invert_orange=True, normalize=False, ball_prediction=True,
            ball_prediction_ticks=horizons, discrete_actions=False,
            no_touch_timeout_seconds=120.0, game_mode="hoops",
        )
        self.addCleanup(cached.close)
        self.addCleanup(uncached.close)
        self.assertTrue(cached._env.ball_prediction_cache)
        uncached._env.ball_prediction_cache = False
        self.assertFalse(uncached._env.ball_prediction_cache)

        # 1. Untouched trajectories (free flight, floor roll, walls/corners, backboard,
        # rim bounce, tip-off launch, swish goal auto-reset) over 40 frameskip=8 steps (320 ticks),
        # crossing both tip-off launch (tick 33) and cache horizon expiry (256 ticks).
        cached.reset()
        uncached.reset()
        for env in (cached, uncached):
            _park_demoed_cars(env)

        init_pos = torch.tensor(
            [
                [0.0, 0.0, 93.15],          # 0: tip-off launch
                [0.0, 200.0, 1200.0],       # 1: free flight + bounces
                [0.0, 0.0, 98.3738],        # 2: floor roll
                [2000.0, 0.0, 600.0],       # 3: sidewall + corner
                [0.0, 2200.0, 1100.0],      # 4: backboard
                [0.0, 1800.0, 420.0],       # 5: rim bounce
                [0.0, 3232.0, 750.0],       # 6: swish goal -> auto-reset!
                [-1400.0, -2000.0, 700.0],  # 7: corner + rim area
            ],
            device=cached.device,
            dtype=torch.float32,
        )
        init_vel = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [500.0, -350.0, 300.0],
                [600.0, 400.0, 0.0],
                [1900.0, 300.0, 100.0],
                [0.0, 1900.0, 100.0],
                [0.0, 1500.0, 100.0],
                [0.0, 0.0, -550.0],
                [-1400.0, -1600.0, 200.0],
            ],
            device=cached.device,
            dtype=torch.float32,
        )
        init_ang = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, -2.0, 0.5],
                [0.5, -0.5, 0.0],
                [1.0, 2.0, -1.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [2.0, -1.0, 1.0],
            ],
            device=cached.device,
            dtype=torch.float32,
        )
        obs_c0 = cached.set_ball(init_pos, init_vel, init_ang)
        obs_u0 = uncached.set_ball(init_pos, init_vel, init_ang)
        torch.testing.assert_close(obs_c0.ball_prediction, obs_u0.ball_prediction, rtol=0, atol=1e-4)

        cached.reset_ball_prediction_cache_stats()
        zact = torch.zeros((n_sim * 2, 7), device=cached.device, dtype=torch.float32)
        goal_seen = False
        for step_idx in range(40):
            oc, _, tc, _, _ = cached.step(zact)
            ou, _, tu, _, _ = uncached.step(zact)
            torch.testing.assert_close(oc.ball_prediction, ou.ball_prediction, rtol=0, atol=1e-4)
            tbp_c = cached._tensor(cached._env.get_transition_ball_prediction(), copy=True)
            tbp_u = uncached._tensor(uncached._env.get_transition_ball_prediction(), copy=True)
            torch.testing.assert_close(tbp_c, tbp_u, rtol=0, atol=1e-4)
            if bool(tc.view(n_sim, 2)[6, 0].item()):
                goal_seen = True
        self.assertTrue(goal_seen)

        checks, hits = cached.ball_prediction_cache_stats()
        self.assertGreater(checks, 0)
        # Across 40 untouched steps (with 1 goal auto-reset and 1 horizon refill at step 33),
        # hit rate must be well above 85%.
        self.assertGreater(hits / checks, 0.85)

        # 2. Mid-flight car-ball touch must immediately invalidate cache and match uncached.
        cached.reset()
        uncached.reset()
        yaw = math.pi / 2
        cp = torch.tensor([[[0.0, -600.0, 600.0], [-2000.0, 2000.0, 17.0]]] * n_sim, device=cached.device)
        cr = torch.tensor([[[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], [0.0, 0.0, 0.0, 1.0]]] * n_sim, device=cached.device)
        cv = torch.tensor([[[0.0, 1200.0, 100.0], [0.0, 0.0, 0.0]]] * n_sim, device=cached.device)
        cd = torch.tensor([[False, True]] * n_sim, device=cached.device)
        cb = torch.tensor([[100.0, 0.0]] * n_sim, device=cached.device)
        bp = torch.tensor([[0.0, 100.0, 610.0]] * n_sim, device=cached.device)
        bv = torch.tensor([[0.0, 0.0, 150.0]] * n_sim, device=cached.device)
        ba = torch.zeros((n_sim, 3), device=cached.device)
        for env in (cached, uncached):
            env.set_car(cp, cr, cv, torch.zeros_like(cv), cd, boost=cb)
            env.set_ball(bp, bv, ba)

        boost_act = torch.zeros((n_sim, 2, 7), device=cached.device, dtype=torch.float32)
        boost_act[:, 0, 2] = 1.0  # throttle
        boost_act[:, 0, 4] = 1.0  # boost
        boost_act_flat = boost_act.reshape(n_sim * 2, 7)

        # Warm cache before contact, then watch invalidation on contact step.
        cached.reset_ball_prediction_cache_stats()
        misses_after_warm = 0
        for step_idx in range(15):
            prev_checks, prev_hits = cached.ball_prediction_cache_stats()
            oc, _, _, _, _ = cached.step(boost_act_flat)
            ou, _, _, _, _ = uncached.step(boost_act_flat)
            torch.testing.assert_close(oc.ball_prediction, ou.ball_prediction, rtol=0, atol=1e-4)
            cur_checks, cur_hits = cached.ball_prediction_cache_stats()
            if step_idx > 0:
                misses_after_warm += (cur_checks - prev_checks) - (cur_hits - prev_hits)
        self.assertGreater(misses_after_warm, 0)

        # 3. Explicit reset() and set_ball() must invalidate and match uncached immediately.
        oc_r = cached.reset()
        ou_r = uncached.reset()
        torch.testing.assert_close(oc_r.ball_prediction, ou_r.ball_prediction, rtol=0, atol=1e-4)

        new_pos = torch.tensor([[500.0, -800.0, 900.0]] * n_sim, device=cached.device)
        new_vel = torch.tensor([[-400.0, 1100.0, 200.0]] * n_sim, device=cached.device)
        oc_s = cached.set_ball(new_pos, new_vel, torch.zeros((n_sim, 3), device=cached.device))
        ou_s = uncached.set_ball(new_pos, new_vel, torch.zeros((n_sim, 3), device=cached.device))
        torch.testing.assert_close(oc_s.ball_prediction, ou_s.ball_prediction, rtol=0, atol=1e-4)


@unittest.skipUnless(HAS_ROCKETSIM_HOOPS, "RocketSim Hoops meshes not available")
class HoopsRocketSimParityTests(unittest.TestCase):
    """Strict empirical parity checks between CARL Hoops and RocketSim Hoops."""

    @classmethod
    def setUpClass(cls):
        _ensure_rocketsim()

    def _compare_ball_trajectories(self, init_states, ticks_list=(120, 240, 360)):
        n = len(init_states)
        env = CARLTorchVectorEnv(
            n_sim=n,
            n_blue=1,
            n_orange=1,
            seed=42,
            frameskip=1,
            invert_orange=False,
            normalize=False,
            discrete_actions=True,
            no_touch_timeout_seconds=120.0,
            game_mode="hoops",
        )
        self.addCleanup(env.close)
        env.reset()
        _park_demoed_cars(env)

        pos_t = torch.tensor([s[0] for s in init_states], device=env.device, dtype=torch.float32)
        vel_t = torch.tensor([s[1] for s in init_states], device=env.device, dtype=torch.float32)
        ang_t = torch.tensor([s[2] for s in init_states], device=env.device, dtype=torch.float32)
        env.set_ball(pos_t, vel_t, ang_t)

        rs_arena = rs.Arena(rs.GameMode.HOOPS, tick_rate=120.0)
        rs_res = {t: np.zeros((n, 6), dtype=np.float32) for t in ticks_list}
        rs_scored = {t: np.zeros(n, dtype=bool) for t in ticks_list}
        sc_flag = [False]
        rs_arena.set_goal_score_callback(
            lambda arena, team, data: sc_flag.__setitem__(0, True), None
        )

        for i, (p, v, a) in enumerate(init_states):
            sc_flag[0] = False
            bs = rs.BallState()
            bs.pos = rs.Vec(*map(float, p))
            bs.vel = rs.Vec(*map(float, v))
            bs.ang_vel = rs.Vec(*map(float, a))
            rs_arena.ball.set_state(bs)
            prev = 0
            for t in ticks_list:
                for _ in range(t - prev):
                    rs_arena.step(1)
                st = rs_arena.ball.get_state()
                rs_res[t][i] = [st.pos.x, st.pos.y, st.pos.z, st.vel.x, st.vel.y, st.vel.z]
                rs_scored[t][i] = sc_flag[0]
                prev = t

        carl_res = {t: np.zeros((n, 6), dtype=np.float32) for t in ticks_list}
        carl_scored = {t: np.zeros(n, dtype=bool) for t in ticks_list}
        sc_carl = np.zeros(n, dtype=bool)
        zact = torch.zeros((n * 2, 7), device=env.device, dtype=torch.int32)
        for t in range(1, max(ticks_list) + 1):
            obs, _, term, _, _ = env.step(zact)
            sc_carl |= term.view(n, 2)[:, 0].cpu().numpy()
            if t in ticks_list:
                carl_res[t] = obs.view(n, 2, -1)[:, 0, :6].cpu().numpy()
                carl_scored[t] = sc_carl.copy()

        metrics = {}
        for t in ticks_list:
            mask = (~rs_scored[t]) & (~carl_scored[t])
            agree = float(np.mean(rs_scored[t] == carl_scored[t]))
            if mask.any():
                pe = np.linalg.norm(carl_res[t][mask, :3] - rs_res[t][mask, :3], axis=1)
                ve = np.linalg.norm(carl_res[t][mask, 3:6] - rs_res[t][mask, 3:6], axis=1)
                metrics[t] = {
                    "unscored": int(mask.sum()),
                    "goal_agree": agree,
                    "pos_med": float(np.median(pe)),
                    "pos_p95": float(np.percentile(pe, 95)),
                    "pos_max": float(pe.max()),
                    "vel_med": float(np.median(ve)),
                    "vel_p95": float(np.percentile(ve, 95)),
                    "vel_max": float(ve.max()),
                }
            else:
                metrics[t] = {"unscored": 0, "goal_agree": agree}
        return metrics

    def test_kickoff_spawns_and_tipoff_launch(self):
        env = CARLTorchVectorEnv(
            n_sim=16, n_blue=2, n_orange=2, seed=7, frameskip=1,
            invert_orange=False, normalize=False, discrete_actions=True,
            no_touch_timeout_seconds=120.0, game_mode="hoops",
        )
        self.addCleanup(env.close)
        obs0 = env.reset()

        valid_blue = {
            (-1536.0, -3072.0),
            (1536.0, -3072.0),
            (-256.0, -2816.0),
            (256.0, -2816.0),
            (0.0, -3200.0),
        }
        cars0 = obs0.cars.view(16, 4, 4, -1)[:, 0].cpu().numpy()
        for s in range(16):
            for c in range(2):
                bx, by, bz = cars0[s, c, 0], cars0[s, c, 1], cars0[s, c, 2]
                ox, oy, oz = cars0[s, c + 2, 0], cars0[s, c + 2, 1], cars0[s, c + 2, 2]
                self.assertIn((round(float(bx), 1), round(float(by), 1)), valid_blue)
                self.assertAlmostEqual(float(bz), 17.0, places=3)
                self.assertAlmostEqual(float(ox), -float(bx), places=3)
                self.assertAlmostEqual(float(oy), -float(by), places=3)
                self.assertAlmostEqual(float(oz), 17.0, places=3)
                self.assertAlmostEqual(float(cars0[s, c, 10]), 1.0, places=4)     # Blue +Y
                self.assertAlmostEqual(float(cars0[s, c + 2, 10]), -1.0, places=4)  # Orange -Y
                self.assertAlmostEqual(float(cars0[s, c, 15]), 100.0 / 3.0, places=2)

        # Exact tick-by-tick tip-off parity against RocketSim over 180 ticks
        rs_a = rs.Arena(rs.GameMode.HOOPS, tick_rate=120.0)
        rs_a.reset_kickoff(0)
        zact = torch.zeros((64, 7), device=env.device, dtype=torch.int32)
        max_pe = 0.0
        max_ve = 0.0
        for tick in range(1, 181):
            obs, _, _, _, _ = env.step(zact)
            rs_a.step(1)
            cb = obs.view(16, 4, -1)[0, 0, :6].cpu().numpy()
            rb = rs_a.ball.get_state()
            rb_arr = np.array([rb.pos.x, rb.pos.y, rb.pos.z, rb.vel.x, rb.vel.y, rb.vel.z])
            max_pe = max(max_pe, float(np.linalg.norm(cb[:3] - rb_arr[:3])))
            max_ve = max(max_ve, float(np.linalg.norm(cb[3:6] - rb_arr[3:6])))
            if tick == 32:
                self.assertAlmostEqual(float(cb[5]), 0.0, places=4)
            elif tick == 33:
                self.assertGreater(float(cb[5]), 990.0)
        self.assertLess(max_pe, 1e-2)
        self.assertLess(max_ve, 1e-2)

    def test_20_boost_pads_positions_pickup_and_respawns(self):
        rs_a = rs.Arena(rs.GameMode.HOOPS, tick_rate=120.0)
        rs_pads = rs_a.get_boost_pads()
        carl_pads = carl.HOOPS_BOOST_PAD_POSITIONS
        self.assertEqual(len(rs_pads), 20)
        self.assertEqual(len(carl_pads), 20)
        for rp, cp in zip(rs_pads, carl_pads):
            dist = math.dist((rp.get_pos().x, rp.get_pos().y, rp.get_pos().z), cp)
            self.assertLess(dist, 0.02)

        env = CARLTorchVectorEnv(
            n_sim=20, n_blue=1, n_orange=1, seed=1, frameskip=1,
            invert_orange=False, normalize=False, boost_pad_timers=True,
            discrete_actions=True, no_touch_timeout_seconds=120.0, game_mode="hoops",
        )
        self.addCleanup(env.close)
        env.reset()

        cpos = torch.zeros((20, 2, 3), device=env.device)
        for i, (px, py, pz) in enumerate(carl_pads):
            cpos[i, 0] = torch.tensor([px, py, pz], device=env.device)
            cpos[i, 1] = torch.tensor([0.0, 0.0, 1500.0], device=env.device)
        crot = torch.tensor([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]], device=env.device).repeat(20, 1, 1)
        cz = torch.zeros((20, 2, 3), device=env.device)
        demo = torch.tensor([[False, True]], device=env.device).repeat(20, 1)
        boost0 = torch.zeros((20, 2), device=env.device)
        env.set_ball(
            torch.tensor([[500.0, 500.0, 1500.0]] * 20, device=env.device),
            torch.zeros((20, 3), device=env.device),
            torch.zeros((20, 3), device=env.device),
        )
        env.set_car(cpos, crot, cz, cz, demo, boost=boost0)
        zact = torch.zeros((40, 7), device=env.device, dtype=torch.int32)
        obs, _, _, _, _ = env.step(zact)
        picked = obs.view(20, 2, -1)[:, 0, carl.OBS_BALL + carl.OBS_BOOST].cpu().numpy()

        cpos[:, 0] = torch.tensor([0.0, 0.0, 1500.0], device=env.device)
        env.set_car(cpos, crot, cz, cz, demo, boost=boost0)
        respawn_tick = np.full(20, -1)
        for t in range(1, 1210):
            obs, _, _, _, _ = env.step(zact)
            active = obs.boost_pad_active.view(20, 2, 20)[:, 0, :].cpu().numpy()
            for i in range(20):
                if respawn_tick[i] < 0 and active[i, i]:
                    respawn_tick[i] = t

        for i, rp in enumerate(rs_pads):
            if rp.is_big:
                self.assertAlmostEqual(float(picked[i]), 100.0, places=3)
                self.assertEqual(int(respawn_tick[i]), 1201)
            else:
                self.assertAlmostEqual(float(picked[i]), 12.0, places=3)
                self.assertEqual(int(respawn_tick[i]), 480)

    def test_goal_detection_agreement_both_hoops(self):
        rng = np.random.default_rng(999)
        pts = []
        for sign in (-1.0, 1.0):
            for _ in range(250):
                pts.append([
                    float(rng.uniform(-900.0, 900.0)),
                    float(sign * rng.uniform(2100.0, 3580.0)),
                    float(rng.uniform(100.0, 420.0)),
                ])
        n = len(pts)

        rs_a = rs.Arena(rs.GameMode.HOOPS, tick_rate=120.0)
        mc = rs_a.get_mutator_config()
        mc.gravity = rs.Vec(0, 0, 0)
        rs_a.set_mutator_config(mc)
        ev = []
        rs_a.set_goal_score_callback(lambda arena, team, data: ev.append(int(team)), None)
        rs_goals = np.zeros(n, dtype=np.int32)
        for i, p in enumerate(pts):
            ev.clear()
            bs = rs.BallState()
            bs.pos = rs.Vec(*p)
            bs.vel = rs.Vec(0, 0, 0)
            rs_a.ball.set_state(bs)
            rs_a.step(1)
            if ev:
                rs_goals[i] = 1 if ev[0] == 0 else -1

        env = CARLTorchVectorEnv(
            n_sim=n, n_blue=1, n_orange=1, seed=1, frameskip=1,
            invert_orange=False, normalize=False, discrete_actions=True,
            no_touch_timeout_seconds=120.0, game_mode="hoops",
        )
        self.addCleanup(env.close)
        env.reset()
        _park_demoed_cars(env)
        env.set_ball(
            torch.tensor(pts, device=env.device, dtype=torch.float32),
            torch.zeros((n, 3), device=env.device),
            torch.zeros((n, 3), device=env.device),
        )
        _, rew, _, _, _ = env.step(torch.zeros((n * 2, 7), device=env.device, dtype=torch.int32))
        carl_goals = rew.view(n, 2)[:, 0].cpu().numpy().astype(np.int32)

        self.assertTrue(np.array_equal(carl_goals, rs_goals))
        self.assertGreater(int(np.sum(rs_goals == 1)), 40)
        self.assertGreater(int(np.sum(rs_goals == -1)), 40)

    def test_targeted_ball_trajectories(self):
        # Free flight & air drag
        m_air = self._compare_ball_trajectories(
            [
                ([0.0, 200.0, 900.0], [500.0, -300.0, 600.0], [1.0, -2.0, 0.5]),
                ([-800.0, -600.0, 1200.0], [400.0, 500.0, 200.0], [0.0, 0.0, 0.0]),
            ],
            ticks_list=(120,),
        )
        self.assertLess(m_air[120]["pos_max"], 0.01)
        self.assertLess(m_air[120]["vel_max"], 0.01)

        # Floor rolling
        m_floor = self._compare_ball_trajectories(
            [
                ([100.0, 200.0, 98.38], [1200.0, 400.0, 0.0], [0.0, 0.0, 0.0]),
                ([-500.0, -800.0, 98.38], [800.0, 1500.0, 0.0], [2.0, -3.0, 1.0]),
            ],
            ticks_list=(120, 240),
        )
        self.assertLess(m_floor[240]["pos_max"], 0.05)

        # Side walls, ceiling, corners
        m_walls = self._compare_ball_trajectories(
            [
                ([2500.0, 0.0, 500.0], [2000.0, 500.0, 300.0], [1.0, 0.0, 2.0]),
                ([-2500.0, 0.0, 600.0], [-2200.0, -800.0, 100.0], [0.0, 2.0, -1.0]),
                ([2200.0, 2600.0, 500.0], [1500.0, 1500.0, 200.0], [0.5, -0.5, 1.0]),
                ([0.0, 0.0, 1500.0], [600.0, 400.0, 1500.0], [1.0, 1.0, 1.0]),
            ],
            ticks_list=(120, 240, 360),
        )
        self.assertLess(m_walls[360]["pos_max"], 0.05)

        # Backboard bounces (staying clear of rim)
        m_back = self._compare_ball_trajectories(
            [
                ([0.0, 3000.0, 1100.0], [200.0, 2000.0, 300.0], [0.0, 1.0, 0.0]),
                ([-600.0, -3000.0, 1100.0], [300.0, -2200.0, 200.0], [-2.0, 0.5, 0.0]),
            ],
            ticks_list=(120, 240),
        )
        self.assertLess(m_back[240]["pos_max"], 0.05)

        # Clean shots dropping into both hoops -> 100% goal agreement
        m_shots = self._compare_ball_trajectories(
            [
                ([0.0, 2400.0, 750.0], [0.0, 1100.0, 200.0], [0.0, 0.0, 0.0]),
                ([0.0, -2400.0, 750.0], [0.0, -1100.0, 200.0], [0.0, 0.0, 0.0]),
                ([200.0, 2900.0, 600.0], [-100.0, 300.0, -300.0], [0.0, 0.0, 0.0]),
                ([-200.0, -2900.0, 600.0], [100.0, -300.0, -300.0], [0.0, 0.0, 0.0]),
            ],
            ticks_list=(120, 240),
        )
        self.assertEqual(m_shots[240]["goal_agree"], 1.0)
        self.assertEqual(m_shots[240]["unscored"], 0)

        # Rim bounces & rolls (exact 5,600-tri rim mesh)
        m_rim = self._compare_ball_trajectories(
            [
                ([0.0, 1800.0, 420.0], [0.0, 1500.0, 100.0], [0.0, 0.0, 0.0]),
                ([0.0, 1900.0, 355.0], [0.0, 1400.0, 0.0], [1.0, 0.0, 0.0]),
                ([500.0, 2100.0, 430.0], [200.0, 1200.0, -50.0], [0.0, 2.0, 0.0]),
                ([0.0, 2320.0, 520.0], [0.0, 120.0, -150.0], [0.0, 0.0, 0.0]),
                ([700.0, 3000.0, 550.0], [-80.0, 50.0, -200.0], [0.0, 1.0, 0.0]),
                ([0.0, 1800.0, 120.0], [0.0, 1600.0, 0.0], [0.0, 0.0, 0.0]),
            ],
            ticks_list=(60, 120),
        )
        self.assertEqual(m_rim[120]["goal_agree"], 1.0)
        self.assertLess(m_rim[60]["pos_med"], 2.0)

    def test_ssl_hoops_ball_trajectories_and_gpu_ball_pred(self):
        if not SSL_SHARD_PATH.is_file():
            self.skipTest(f"SSL Hoops shard missing: {SSL_SHARD_PATH}")
        data = np.load(SSL_SHARD_PATH)
        ball_all = data["ball"]
        valid = (ball_all[:, 2] > 275.0) | (np.abs(ball_all[:, 1]) < 2200.0)
        valid &= np.linalg.norm(ball_all[:, 3:6], axis=1) > 50.0
        rng = np.random.default_rng(12345)
        idxs = rng.choice(np.flatnonzero(valid), size=128, replace=False)
        ssl_states = [
            (ball_all[i, :3].tolist(), ball_all[i, 3:6].tolist(), ball_all[i, 6:9].tolist())
            for i in idxs
        ]

        metrics = self._compare_ball_trajectories(ssl_states, ticks_list=(120, 240, 360))
        self.assertLess(metrics[120]["pos_med"], 0.01)
        self.assertLess(metrics[120]["pos_p95"], 0.05)
        self.assertLess(metrics[240]["pos_med"], 0.01)
        self.assertLess(metrics[360]["pos_med"], 0.01)
        self.assertGreaterEqual(metrics[120]["goal_agree"], 0.98)

        # GPU ball prediction vs RocketSim across policy horizons (30, 60, 120, 240, 360)
        sample = ball_all[idxs[:64]]
        horizons = (30, 60, 120, 240, 360)
        env = CARLTorchVectorEnv(
            n_sim=64, n_blue=2, n_orange=2, seed=42, frameskip=8,
            invert_orange=False, normalize=False, ball_prediction=True,
            ball_prediction_ticks=horizons, discrete_actions=True,
            no_touch_timeout_seconds=120.0, game_mode="hoops",
        )
        self.addCleanup(env.close)
        env.reset()
        obs = env.set_ball(
            torch.tensor(sample[:, :3], device=env.device),
            torch.tensor(sample[:, 3:6], device=env.device),
            torch.tensor(sample[:, 6:9], device=env.device),
        )
        carl_pred = obs.ball_prediction.view(64, 4, 5, 6)[:, 0].cpu().numpy()

        rs_a = rs.Arena(rs.GameMode.HOOPS, tick_rate=120.0)
        rs_pred = np.zeros((64, 5, 6), dtype=np.float32)
        for i in range(64):
            bs = rs.BallState()
            bs.pos = rs.Vec(*map(float, sample[i, :3]))
            bs.vel = rs.Vec(*map(float, sample[i, 3:6]))
            bs.ang_vel = rs.Vec(*map(float, sample[i, 6:9]))
            rs_a.ball.set_state(bs)
            prev = 0
            for k, h in enumerate(horizons):
                rs_a.step(h - prev)
                st = rs_a.ball.get_state()
                rs_pred[i, k] = [st.pos.x, st.pos.y, st.pos.z, st.vel.x, st.vel.y, st.vel.z]
                prev = h

        for k in range(5):
            not_frozen = np.linalg.norm(carl_pred[:, k, 3:6], axis=1) > 1e-3
            pe = np.linalg.norm(carl_pred[not_frozen, k, :3] - rs_pred[not_frozen, k, :3], axis=1)
            self.assertLess(float(np.median(pe)), 0.01)

    def test_car_physics_wall_climbs_and_car_ball_hits(self):
        scenarios = [
            (
                "Steer + powerslide",
                {"pos": [-500.0, -1000.0, 17.0], "vel": [0.0, 1200.0, 0.0], "yaw": math.pi / 2, "boost": 50.0},
                {"pos": [1500.0, 1500.0, 98.38], "vel": [0.0, 0.0, 0.0]},
                lambda t: (1.0 if t < 60 else -0.5, 0.0, 1.0, 1.0 if 20 <= t < 50 else 0.0, 0.0, 0.0, 0.0),
                120,
                0.05,
                0.05,
            ),
            (
                "Aerial boost hit",
                {"pos": [0.0, -400.0, 600.0], "vel": [0.0, 1200.0, 200.0], "yaw": math.pi / 2, "boost": 100.0},
                {"pos": [0.0, 100.0, 620.0], "vel": [0.0, 0.0, 200.0]},
                lambda t: (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
                90,
                0.05,
                5.0,
            ),
            (
                "Front-flip strike",
                {"pos": [0.0, -1000.0, 17.0], "vel": [0.0, 1000.0, 0.0], "yaw": math.pi / 2, "boost": 100.0},
                {"pos": [0.0, 200.0, 130.0], "vel": [0.0, 0.0, 0.0]},
                lambda t: (0.0, -1.0 if 48 <= t <= 55 else 0.0, 1.0, 0.0, 1.0 if t < 40 else 0.0, 0.0, 1.0 if (40 <= t <= 45 or 50 <= t <= 53) else 0.0),
                120,
                2.0,
                10.0,
            ),
            (
                "Sidewall climb",
                {"pos": [2200.0, 0.0, 17.0], "vel": [1200.0, 0.0, 0.0], "yaw": 0.0, "boost": 100.0},
                {"pos": [-1500.0, 0.0, 98.38], "vel": [0.0, 0.0, 0.0]},
                lambda t: (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
                120,
                10.0,
                0.05,
            ),
            (
                "Backboard climb",
                {"pos": [1800.0, 2600.0, 17.0], "vel": [0.0, 1200.0, 0.0], "yaw": math.pi / 2, "boost": 100.0},
                {"pos": [-1500.0, 0.0, 98.38], "vel": [0.0, 0.0, 0.0]},
                lambda t: (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
                120,
                10.0,
                0.05,
            ),
        ]

        for label, car_init, ball_init, ctrl_fn, n_ticks, max_car_err, max_ball_err in scenarios:
            with self.subTest(scenario=label):
                env = CARLTorchVectorEnv(
                    n_sim=1, n_blue=1, n_orange=1, seed=42, frameskip=1,
                    invert_orange=False, normalize=False, discrete_actions=False,
                    no_touch_timeout_seconds=120.0, game_mode="hoops",
                )
                self.addCleanup(env.close)
                env.reset()
                yaw = car_init["yaw"]
                cp = torch.tensor([[car_init["pos"], [-2000.0, 2000.0, 17.0]]], device=env.device, dtype=torch.float32)
                cr = torch.tensor([[[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], [0.0, 0.0, 0.0, 1.0]]], device=env.device, dtype=torch.float32)
                cv = torch.tensor([[car_init["vel"], [0.0, 0.0, 0.0]]], device=env.device, dtype=torch.float32)
                env.set_car(
                    cp, cr, cv, torch.zeros((1, 2, 3), device=env.device),
                    torch.tensor([[False, True]], device=env.device),
                    boost=torch.tensor([[car_init["boost"], 0.0]], device=env.device, dtype=torch.float32),
                )
                env.set_ball(
                    torch.tensor([ball_init["pos"]], device=env.device, dtype=torch.float32),
                    torch.tensor([ball_init["vel"]], device=env.device, dtype=torch.float32),
                    torch.zeros((1, 3), device=env.device),
                )

                rs_a = rs.Arena(rs.GameMode.HOOPS, tick_rate=120.0)
                rc0 = rs_a.add_car(rs.Team.BLUE, rs.CarConfig(rs.CarConfig.OCTANE))
                cs = rc0.get_state()
                cs.pos = rs.Vec(*car_init["pos"])
                cs.vel = rs.Vec(*car_init["vel"])
                cs.rot_mat = rs.RotMat(
                    rs.Vec(math.cos(yaw), math.sin(yaw), 0.0),
                    rs.Vec(-math.sin(yaw), math.cos(yaw), 0.0),
                    rs.Vec(0.0, 0.0, 1.0),
                )
                cs.boost = car_init["boost"]
                rc0.set_state(cs)
                bs = rs.BallState()
                bs.pos = rs.Vec(*ball_init["pos"])
                bs.vel = rs.Vec(*ball_init["vel"])
                rs_a.ball.set_state(bs)

                for t in range(n_ticks):
                    horiz, vert, th, sl, bo_on, ro, ju = ctrl_fn(t)
                    act = torch.tensor(
                        [[horiz, vert, th, sl, bo_on, ro, ju], [0.0] * 7],
                        device=env.device, dtype=torch.float32,
                    )
                    obs, _, _, _, _ = env.step(act)
                    rctrl = rs.CarControls()
                    rctrl.throttle = th
                    rctrl.steer = horiz
                    rctrl.yaw = horiz
                    rctrl.pitch = vert
                    rctrl.roll = ro
                    rctrl.boost = bool(bo_on >= 0.5)
                    rctrl.jump = bool(ju >= 0.5)
                    rctrl.handbrake = bool(sl >= 0.5)
                    rc0.set_controls(rctrl)
                    rs_a.step(1)

                c_ball = obs[0, :3].cpu().numpy()
                c_car = obs[0, 9:12].cpu().numpy()
                rb = rs_a.ball.get_state()
                rc = rc0.get_state()
                r_ball = np.array([rb.pos.x, rb.pos.y, rb.pos.z])
                r_car = np.array([rc.pos.x, rc.pos.y, rc.pos.z])
                self.assertLess(float(np.linalg.norm(c_car - r_car)), max_car_err)
                self.assertLess(float(np.linalg.norm(c_ball - r_ball)), max_ball_err)


    def test_hoops_net_ball_only_and_rim_collision(self):
        """Hoops nets (mesh_2/mesh_3) are ball-only: cars pass through, rims & ball-net collide."""
        # (1) Solo car drives cleanly through y=+-2200 in both directions and mid-height,
        # matching RocketSim with sub-0.05 UU error.
        net_pass_scenarios = [
            ("Orange net inside->out", [256.0, 2816.0, 17.0], [0.0, 0.0, 0.0], -math.pi / 2, 1.0, 200, lambda y: y < 1800.0),
            ("Orange net outside->in", [256.0, 1500.0, 17.0], [0.0, 0.0, 0.0], math.pi / 2, 1.0, 200, lambda y: y > 2600.0),
            ("Blue net inside->out", [-256.0, -2816.0, 17.0], [0.0, 0.0, 0.0], math.pi / 2, 1.0, 200, lambda y: y > -1800.0),
            ("Blue net outside->in", [-256.0, -1500.0, 17.0], [0.0, 0.0, 0.0], -math.pi / 2, 1.0, 200, lambda y: y < -2600.0),
            ("Mid-height through orange net", [0.0, 1800.0, 150.0], [0.0, 1500.0, 0.0], math.pi / 2, 0.0, 60, lambda y: y > 2500.0),
            ("Mid-height through blue net", [0.0, -1800.0, 150.0], [0.0, -1500.0, 0.0], -math.pi / 2, 0.0, 60, lambda y: y < -2500.0),
        ]
        for label, pos, vel, yaw, throttle, n_ticks, y_check in net_pass_scenarios:
            with self.subTest(scenario=label):
                env = CARLTorchVectorEnv(
                    n_sim=1, n_blue=1, n_orange=1, seed=42, frameskip=1,
                    invert_orange=False, normalize=False, discrete_actions=False,
                    no_touch_timeout_seconds=120.0, game_mode="hoops",
                )
                self.addCleanup(env.close)
                env.reset()
                cp = torch.tensor([[pos, [-2000.0, 0.0, 17.0]]], device=env.device, dtype=torch.float32)
                cr = torch.tensor(
                    [[[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], [0.0, 0.0, 0.0, 1.0]]],
                    device=env.device, dtype=torch.float32,
                )
                cv = torch.tensor([[vel, [0.0, 0.0, 0.0]]], device=env.device, dtype=torch.float32)
                env.set_car(
                    cp, cr, cv, torch.zeros((1, 2, 3), device=env.device),
                    torch.tensor([[False, True]], device=env.device),
                )
                env.set_ball(
                    torch.tensor([[-2500.0, 0.0, 100.0]], device=env.device, dtype=torch.float32),
                    torch.zeros((1, 3), device=env.device, dtype=torch.float32),
                    torch.zeros((1, 3), device=env.device, dtype=torch.float32),
                )

                rs_a = rs.Arena(rs.GameMode.HOOPS, tick_rate=120.0)
                rc0 = rs_a.add_car(rs.Team.BLUE, rs.CarConfig(rs.CarConfig.OCTANE))
                cs = rc0.get_state()
                cs.pos = rs.Vec(*pos)
                cs.vel = rs.Vec(*vel)
                cs.rot_mat = rs.RotMat(
                    rs.Vec(math.cos(yaw), math.sin(yaw), 0.0),
                    rs.Vec(-math.sin(yaw), math.cos(yaw), 0.0),
                    rs.Vec(0.0, 0.0, 1.0),
                )
                rc0.set_state(cs)
                bs = rs.BallState()
                bs.pos = rs.Vec(-2500.0, 0.0, 100.0)
                rs_a.ball.set_state(bs)

                act = torch.tensor(
                    [[0.0, 0.0, throttle, 0.0, 0.0, 0.0, 0.0], [0.0] * 7],
                    device=env.device, dtype=torch.float32,
                )
                rctrl = rs.CarControls()
                rctrl.throttle = throttle
                for _ in range(n_ticks):
                    obs, _, _, _, _ = env.step(act)
                    rc0.set_controls(rctrl)
                    rs_a.step(1)

                c_car = obs[0, 9:12].cpu().numpy()
                rc = rc0.get_state()
                r_car = np.array([rc.pos.x, rc.pos.y, rc.pos.z])
                self.assertTrue(y_check(float(c_car[1])), f"{label}: car stuck at y={c_car[1]:.1f}")
                self.assertLess(float(np.linalg.norm(c_car - r_car)), 0.05)

        # (2) Cars still collide with the Hoops rims (mesh_0 / mesh_1).
        for label, sign in (("Orange rim (mesh_0)", 1.0), ("Blue rim (mesh_1)", -1.0)):
            with self.subTest(scenario=label):
                env = CARLTorchVectorEnv(
                    n_sim=1, n_blue=1, n_orange=1, seed=42, frameskip=1,
                    invert_orange=False, normalize=False, discrete_actions=False,
                    no_touch_timeout_seconds=120.0, game_mode="hoops",
                )
                self.addCleanup(env.close)
                env.reset()
                yaw = sign * math.pi / 2
                cp = torch.tensor(
                    [[[0.0, sign * 1800.0, 350.0], [-2000.0, 0.0, 17.0]]],
                    device=env.device, dtype=torch.float32,
                )
                cr = torch.tensor(
                    [[[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], [0.0, 0.0, 0.0, 1.0]]],
                    device=env.device, dtype=torch.float32,
                )
                cv = torch.tensor(
                    [[[0.0, sign * 1500.0, 0.0], [0.0, 0.0, 0.0]]],
                    device=env.device, dtype=torch.float32,
                )
                env.set_car(
                    cp, cr, cv, torch.zeros((1, 2, 3), device=env.device),
                    torch.tensor([[False, True]], device=env.device),
                )
                env.set_ball(
                    torch.tensor([[-2500.0, 0.0, 100.0]], device=env.device, dtype=torch.float32),
                    torch.zeros((1, 3), device=env.device, dtype=torch.float32),
                    torch.zeros((1, 3), device=env.device, dtype=torch.float32),
                )
                act = torch.zeros((2, 7), device=env.device, dtype=torch.float32)
                for _ in range(60):
                    obs, _, _, _, _ = env.step(act)
                c_pos = obs[0, 9:12].cpu().numpy()
                c_vel = obs[0, 12:15].cpu().numpy()
                # Without rim collision, car reaches |y| = 2550 with |vel_y| = 1500.
                self.assertLess(abs(float(c_pos[1])), 2300.0)
                self.assertLess(sign * float(c_vel[1]), 500.0)

        # (3) Ball-vs-net collisions (mesh_2 / mesh_3) remain intact and match RocketSim.
        ball_net_states = [
            ([0.0, 1800.0, 120.0], [0.0, 1600.0, 0.0], [0.0, 0.0, 0.0]),
            ([0.0, -1800.0, 120.0], [0.0, -1600.0, 0.0], [0.0, 0.0, 0.0]),
            ([256.0, 1800.0, 120.0], [0.0, 1200.0, 0.0], [0.0, 0.0, 0.0]),
            ([-256.0, -1800.0, 120.0], [0.0, -1200.0, 0.0], [0.0, 0.0, 0.0]),
        ]
        metrics = self._compare_ball_trajectories(ball_net_states, ticks_list=(60, 120))
        self.assertLess(metrics[60]["pos_max"], 0.05)
        self.assertLess(metrics[120]["pos_max"], 0.1)


if __name__ == "__main__":
    unittest.main()
