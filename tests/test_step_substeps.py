import unittest

import carl
import torch


def _from_dl(obj):
    return torch.utils.dlpack.from_dlpack(obj)


class TestStepContinuousSubsteps(unittest.TestCase):
    def test_substeps_match_sequential_step_continuous(self):
        torch.manual_seed(42)
        n_sim, n_blue, n_orange = 16, 2, 2
        n_cars = n_blue + n_orange
        kwargs = dict(
            n_sim=n_sim,
            n_blue=n_blue,
            n_orange=n_orange,
            seed=7,
            frameskip=8,
            game_mode="hoops",
            ball_prediction=True,
            transition_ball_prediction=False,
        )
        env_seq = carl.Env(**kwargs)
        env_sub = carl.Env(**kwargs)
        env_seq.reset()
        env_sub.reset()

        spans = [1, 3, 4]
        for step_idx in range(12):
            acts = torch.zeros((3, n_sim, n_cars, 7), device="cuda", dtype=torch.float32)
            # Mix throttle, steer, pitch, jump pulse on tick 0, boost
            acts[:, :, :, 2] = 1.0
            acts[:, :, :, 0] = (torch.randint(0, 3, (3, n_sim, n_cars), device="cuda") - 1).float()
            acts[0, :, :, 6] = 1.0  # 1-tick micro-tap jump
            acts[1, :, :, 1] = 1.0  # pitch up on ticks 1..3
            acts[2, :, :, 4] = 1.0  # boost on ticks 4..7

            # Reference: sequential frameskip=1,3,4
            for seg, sp in enumerate(spans):
                env_seq.frameskip = sp
                env_seq.step_continuous(acts[seg])
            env_seq.frameskip = 8
            obs_seq = _from_dl(env_seq.get_obs()).clone()
            bp_seq = _from_dl(env_seq.get_ball_prediction()).clone()

            # Under test: single-graph step_continuous_substeps
            obs_sub = _from_dl(env_sub.step_continuous_substeps(acts, spans)).clone()
            bp_sub = _from_dl(env_sub.get_ball_prediction()).clone()

            max_obs = float((obs_seq - obs_sub).abs().max().item())
            max_bp = float((bp_seq - bp_sub).abs().max().item())
            self.assertEqual(max_obs, 0.0, f"step {step_idx} obs diff={max_obs}")
            self.assertEqual(max_bp, 0.0, f"step {step_idx} bp diff={max_bp}")

    def test_substeps_validation(self):
        env = carl.Env(n_sim=4, n_blue=1, n_orange=1, seed=0, frameskip=8, game_mode="hoops")
        env.reset()
        good = torch.zeros((3, 4, 2, 7), device="cuda", dtype=torch.float32)
        with self.assertRaises(ValueError):
            env.step_continuous_substeps(good, [1, 3, 5])  # sum != 8
        with self.assertRaises(ValueError):
            env.step_continuous_substeps(good, [0, 4, 4])  # span < 1
        with self.assertRaises(ValueError):
            env.step_continuous_substeps(good[:2], [1, 3, 4])  # shape mismatch


if __name__ == "__main__":
    unittest.main()
