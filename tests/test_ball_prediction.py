import unittest

import torch
import carl
from carl.gymnasium.torch import CARLTorchVectorEnv


class BallPredictionTests(unittest.TestCase):

    def make_env(self, n_sim=16, **kwargs):
        env = CARLTorchVectorEnv(
            n_sim=n_sim,
            n_blue=1,
            n_orange=1,
            seed=1234,
            frameskip=8,
            normalize=True,
            invert_orange=True,
            boost_pad_timers=True,
            discrete_actions=True,
            no_touch_timeout_seconds=120.0,
            **kwargs,
        )
        self.addCleanup(env.close)
        return env

    def test_constants_and_disabled_parity(self):
        self.assertEqual(carl.BALL_PRED_COUNT, 5)
        self.assertEqual(carl.BALL_PRED_DIM, 30)

        env_off = self.make_env(n_sim=4, ball_prediction=False)
        env_on = self.make_env(n_sim=4, ball_prediction=True)
        self.assertEqual(env_off.single_observation_space.shape, (144,))
        self.assertEqual(env_on.single_observation_space.shape, (174,))
        with self.assertRaises(ValueError):
            _ = env_off._env.get_transition_ball_prediction()

        obs_off = env_off.reset()
        obs_on = env_on.reset()
        torch.testing.assert_close(obs_on[:, :144], obs_off, rtol=0, atol=0)

    def test_physics_accuracy_and_partial_resets(self):
        n_sim = 16
        env = self.make_env(n_sim=n_sim, ball_prediction=True)
        env.reset()

        # Park demoed cars in opposite corners so they never interfere with the ball.
        car_pos = torch.tensor(
            [[[3500.0, -4500.0, 17.0], [-3500.0, 4500.0, 17.0]]],
            device=env.device,
        ).repeat(n_sim, 1, 1)
        car_rot = torch.tensor(
            [[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]],
            device=env.device,
        ).repeat(n_sim, 1, 1)
        car_zeros = torch.zeros((n_sim, 2, 3), device=env.device)
        demoed = torch.ones((n_sim, 2), device=env.device, dtype=torch.bool)
        env.set_car(car_pos, car_rot, car_zeros, car_zeros, demoed)

        b_pos = torch.tensor([
            [-200.0, 300.0, 93.15],
            [-1500.0, 1000.0, 500.0],
            [2800.0, -2000.0, 900.0],
            [-3200.0, 2600.0, 1200.0],
            [1000.0, 3500.0, 300.0],
            [-2500.0, -3200.0, 1400.0],
            [3600.0, 0.0, 700.0],
            [0.0, 3800.0, 1600.0],
            [2200.0, 2200.0, 400.0],
            [-2200.0, -2200.0, 1700.0],
            [500.0, -1500.0, 250.0],
            [-800.0, 1800.0, 1100.0],
            [3000.0, 1500.0, 600.0],
            [-3000.0, -1500.0, 800.0],
            [1800.0, -3600.0, 1300.0],
            [-1800.0, 3600.0, 500.0],
        ], device=env.device, dtype=torch.float32)
        b_vel = torch.tensor([
            [0.0, 0.0, 0.0],
            [2400.0, 800.0, 1100.0],
            [-2600.0, 1400.0, 600.0],
            [1900.0, -2100.0, 1400.0],
            [2800.0, 900.0, 800.0],
            [-2200.0, -1100.0, 900.0],
            [1800.0, 2000.0, -400.0],
            [2700.0, 600.0, 1200.0],
            [-3000.0, 1200.0, 700.0],
            [2100.0, 1800.0, 1500.0],
            [-1400.0, 2200.0, 1300.0],
            [2500.0, -900.0, -500.0],
            [-1800.0, 2400.0, 950.0],
            [1600.0, -2400.0, 1150.0],
            [2200.0, 1600.0, -600.0],
            [-2200.0, -1600.0, 1050.0],
        ], device=env.device, dtype=torch.float32)
        b_ang = torch.zeros((n_sim, 3), device=env.device, dtype=torch.float32)

        obs0 = env.set_ball(b_pos, b_vel, b_ang)
        expected_dl = 10 if torch.version.hip else 2
        self.assertEqual(torch.from_dlpack(env._env.get_ball_prediction()).__dlpack_device__(), (expected_dl, 0))

        pred0 = obs0[:, -carl.BALL_PRED_DIM:].view(n_sim, 2, carl.BALL_PRED_COUNT, 6).clone()
        # Orange observation negates X and Y and keeps Z unchanged.
        torch.testing.assert_close(pred0[:, 1, :, 0:2], -pred0[:, 0, :, 0:2], rtol=0, atol=1e-6)
        torch.testing.assert_close(pred0[:, 1, :, 2], pred0[:, 0, :, 2], rtol=0, atol=1e-6)
        torch.testing.assert_close(pred0[:, 1, :, 3:5], -pred0[:, 0, :, 3:5], rtol=0, atol=1e-6)
        torch.testing.assert_close(pred0[:, 1, :, 5], pred0[:, 0, :, 5], rtol=0, atol=1e-6)

        horizons = [4, 8, 15, 30, 52]
        zero_actions = torch.zeros((n_sim * 2, 7), device=env.device, dtype=torch.int32)
        for step in range(1, 53):
            obs, _, term, trunc, _ = env.step(zero_actions)
            self.assertFalse(term.any().item())
            self.assertFalse(trunc.any().item())
            if step in horizons:
                k = horizons.index(step)
                err = (obs[:, :6].view(n_sim, 2, 6) - pred0[:, :, k, :]).abs()
                if step in (4, 8, 15):
                    self.assertLess(err[:3].max().item(), 1e-4, f"flat/open-air err at step {step}")
                if step == 4:
                    self.assertLess(err.mean().item(), 0.01)
                elif step == 8:
                    self.assertLess(err.mean().item(), 0.02)
                elif step == 15:
                    self.assertLess(err.mean().item(), 0.04)

        # Partial set_ball updates predictions cleanly for only selected lanes.
        idx = torch.tensor([1, 5, 11], device=env.device, dtype=torch.int64)
        obs_after = env.set_ball(
            torch.tensor([[100.0, 200.0, 500.0], [-500.0, 300.0, 800.0], [0.0, -400.0, 1000.0]], device=env.device),
            torch.tensor([[1200.0, -800.0, 400.0], [-900.0, 1500.0, 200.0], [600.0, 900.0, 1000.0]], device=env.device),
            torch.zeros((3, 3), device=env.device),
            simulation_indices=idx,
        )
        pred_after = obs_after[:, -carl.BALL_PRED_DIM:].view(n_sim, 2, carl.BALL_PRED_COUNT, 6)[idx, :, 0, :].clone()
        for _ in range(4):
            obs, _, term, trunc, _ = env.step(zero_actions)
            self.assertFalse(term.any().item())
            self.assertFalse(trunc.any().item())
        err_after = (obs[:, :6].view(n_sim, 2, 6)[idx] - pred_after).abs().max().item()
        self.assertLess(err_after, 1e-4)

        # Ensure obs0 was owned and untouched by subsequent steps.
        torch.testing.assert_close(obs0[:, -carl.BALL_PRED_DIM:].view(n_sim, 2, carl.BALL_PRED_COUNT, 6), pred0)

    def test_stream_handoff_with_ball_prediction(self):
        def run(synchronize):
            env = self.make_env(n_sim=4, synchronize=synchronize, ball_prediction=True)
            actions = torch.zeros((env.n_envs, 7), dtype=torch.int32, device=env.device)
            frames = [env.reset().clone()]
            for step in range(8):
                if step == 4:
                    zeros = torch.zeros((env.n_sim, 3), device=env.device)
                    position = zeros.clone()
                    position[:, 2] = 800.0
                    env.set_ball(position, zeros, zeros)
                    torch.cuda._sleep(50_000_000)
                    frames.append(env.reset())
                else:
                    frames.append(env.step(actions)[0])
            env.close()
            return frames

        expected = run(synchronize=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            actual = run(synchronize=False)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)

    def test_crossbar_bounce_and_goal_freeze_threshold(self):
        env = self.make_env(n_sim=4, ball_prediction=True)
        env.reset()
        car_pos = torch.tensor(
            [[[3500.0, -4500.0, 17.0], [-3500.0, 4500.0, 17.0]]],
            device=env.device,
        ).repeat(4, 1, 1)
        car_rot = torch.tensor(
            [[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]],
            device=env.device,
        ).repeat(4, 1, 1)
        zeros = torch.zeros((4, 2, 3), device=env.device)
        demoed = torch.ones((4, 2), device=env.device, dtype=torch.bool)
        env.set_car(car_pos, car_rot, zeros, zeros, demoed)

        # 0: crossbar bounce (4900 -> hits crossbar at 5120, bounces back into field)
        # 1: crossbar bevel clip (400, 4900, 575) -> stays in play across 8 steps (no false goal forecast)
        # 2: inside goal mouth below detectGoal() threshold (5214 <= 5215.5) -> not frozen
        # 3: scored past detectGoal() threshold (5216 > 5215.5) -> frozen
        obs0 = env.set_ball(
            torch.tensor([
                [0.0, 4900.0, 635.0],
                [400.0, 4900.0, 575.0],
                [0.0, 5214.0, 200.0],
                [0.0, 5216.0, 200.0],
            ], device=env.device),
            torch.tensor([
                [0.0, 1800.0, 0.0],
                [0.0, 1800.0, 0.0],
                [0.0, -800.0, 0.0],
                [0.0, 500.0, 0.0],
            ], device=env.device),
            torch.zeros((4, 3), device=env.device),
        )
        pred0 = obs0.ball_prediction.view(4, 2, carl.BALL_PRED_COUNT, 6).clone()

        # Sim 3 is frozen at step 0 threshold.
        self.assertTrue(torch.allclose(pred0[3, 0, :, :3], obs0[6:7, :3].expand(5, 3), atol=1e-6))
        self.assertTrue(torch.allclose(pred0[3, 0, :, 3:], torch.zeros((5, 3), device=env.device), atol=1e-6))
        # Sim 2 is NOT frozen (moves toward y < 5214).
        self.assertLess(pred0[2, 0, 0, 1].item(), obs0[4, 1].item())
        # Sim 1 (400, 4900, 575) does NOT falsely predict a scored goal past y=5215.5 at h=8.
        goal_y_norm = (5124.25 + 91.25) / 6000.0
        self.assertLess(pred0[1, 0, 1, 1].item(), goal_y_norm)

        zero_actions = torch.zeros((8, 7), device=env.device, dtype=torch.int32)
        for step in range(1, 9):
            obs, _, term, trunc, _ = env.step(zero_actions)
            self.assertFalse(term[:6].any().item())
            self.assertFalse(trunc.any().item())
            if step == 4:
                actual_4 = obs[:6, :6].view(3, 2, 6)
                self.assertLess(pred0[0, 0, 0, 1].item(), 5120.0 / 6000.0)
                self.assertLess(pred0[0, 0, 0, 4].item(), 0.0)
                self.assertLess(actual_4[0, 0, 4].item(), 0.0)
                torch.testing.assert_close(pred0[0, :, 0, :3], actual_4[0, :, :3], rtol=0.05, atol=0.05)
                torch.testing.assert_close(pred0[2, :, 0, :], actual_4[2], rtol=1e-4, atol=1e-4)
        # Sim 1 stays below goal line at step 8 matching simulator behavior.
        self.assertLess(obs[2, 1].item(), goal_y_norm)
        torch.testing.assert_close(pred0[1, :, 1, :3], obs[2:4, :3], rtol=0.05, atol=0.05)

    def test_action_mask_views_custom_reward_and_final_obs(self):
        for prev in (False, True):
            with self.subTest(previous_controls=prev):
                env_off = self.make_env(n_sim=3, previous_controls=prev, ball_prediction=False)
                env_on = self.make_env(n_sim=3, previous_controls=prev, ball_prediction=True)
                car_pos = torch.tensor(
                    [[[0.0, 0.0, 17.0], [0.0, 2000.0, 17.0]],
                     [[0.0, 0.0, 300.0], [0.0, 2000.0, 300.0]],
                     [[0.0, 0.0, 300.0], [0.0, 2000.0, 300.0]]],
                    device=env_on.device,
                )
                car_rot = torch.tensor([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]], device=env_on.device).repeat(3, 1, 1)
                zeros = torch.zeros((3, 2, 3), device=env_on.device)
                demoed = torch.zeros((3, 2), device=env_on.device, dtype=torch.bool)
                internal = torch.zeros((3, 2, carl.CAR_INTERNAL_SIZE), device=env_on.device)
                # Sim 0 grounded, Sim 1 airborne with unused flip, Sim 2 already flipped.
                internal[1, :, 0] = 1.0  # has_jumped
                internal[1, :, 3] = 0.5  # jump_timer (dodge remaining)
                internal[2, :, 0] = 1.0
                internal[2, :, 1] = 1.0  # has_flipped / double jumped
                internal[2, :, 3] = 0.0

                for e in (env_off, env_on):
                    e.reset()
                obs_off = env_off.set_car(car_pos, car_rot, zeros, zeros, demoed, internal_state=internal)
                obs_on = env_on.set_car(car_pos, car_rot, zeros, zeros, demoed, internal_state=internal)
                torch.testing.assert_close(env_on.action_codec.mask(obs_on), env_off.action_codec.mask(obs_off))

                # Named CARLObservation views must work cleanly with ball_prediction=True.
                _ = obs_on.ego_controller
                _ = obs_on.ego_has_jumped
                _ = obs_on.ego_flip_time
                self.assertEqual(obs_on.ball_prediction.shape, (6, 5, 6))
                if prev:
                    self.assertEqual(obs_on.ego_previous_controls.shape, (6, carl.OBS_PREVIOUS_CONTROLS))
                else:
                    with self.assertRaises(ValueError):
                        _ = obs_on.ego_previous_controls

        # Custom reward comparing current_observation - previous_observation + final_obs in both modes.
        done_seen = []

        def shape_diff_reward(ctx):
            diff = ctx.current_observation - ctx.previous_observation
            if ctx.events.done.any().item():
                done_seen.append(ctx.current_observation.clone())
            return diff[..., :3].norm(dim=-1).view(ctx.actions.shape[:2])

        for defer in (False, True):
            with self.subTest(defer_episode_reporting=defer):
                env = CARLTorchVectorEnv(
                    n_sim=2,
                    n_blue=1,
                    n_orange=1,
                    seed=1234,
                    frameskip=8,
                    normalize=True,
                    invert_orange=True,
                    boost_pad_timers=True,
                    ball_prediction=True,
                    discrete_actions=True,
                    max_ticks=8,
                    overtime_timeout_ticks=8,
                    defer_episode_reporting=defer,
                    reward_funcs=[shape_diff_reward],
                )
                self.addCleanup(env.close)
                env.reset()
                env.set_ball(
                    torch.tensor([[0.0, 0.0, 500.0], [100.0, 200.0, 600.0]], device=env.device),
                    torch.tensor([[500.0, 400.0, 200.0], [-400.0, 600.0, 100.0]], device=env.device),
                    torch.zeros((2, 3), device=env.device),
                )
                acts = torch.zeros((4, 7), device=env.device, dtype=torch.int32)
                for _ in range(4):
                    obs, _, _, trunc, info = env.step(acts)
                    if trunc.all().item():
                        break
                self.assertTrue(trunc.all().item())
                self.assertEqual(obs.shape, (4, 174))
                self.assertEqual(info["final_obs"].shape, (4, 174))
                self.assertGreater(info["final_obs"].ball_prediction.abs().max().item(), 0.0)
                torch.testing.assert_close(done_seen[-1], info["final_obs"], rtol=0, atol=0)
                env.close()


if __name__ == "__main__":
    unittest.main()
