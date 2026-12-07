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


if __name__ == "__main__":
    unittest.main()
