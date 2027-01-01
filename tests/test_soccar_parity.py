"""Regression tests for Soccar sim2real parity fixes (ball pred, coupled 50/50 & pinch, autoflip, demo)."""

import math
import os
from pathlib import Path
import unittest

import torch

import carl

try:
    import RocketSim as rs
except ImportError:
    rs = None

MESH_ROOT = Path(
    os.environ.get("RS_COLLISION_MESHES", "/home/marks/git/hoops-bot/data/collision_meshes")
)
HAS_ROCKETSIM = rs is not None and (MESH_ROOT / "soccar").is_dir()
_RS_INITIALIZED = False


def _ensure_rocketsim():
    global _RS_INITIALIZED
    if not HAS_ROCKETSIM:
        raise unittest.SkipTest("RocketSim with Soccar collision meshes is not available")
    if not _RS_INITIALIZED:
        try:
            rs.init(str(MESH_ROOT))
        except RuntimeError as exc:
            if "already inited" not in str(exc).lower():
                raise
        _RS_INITIALIZED = True


def _euler_to_quat_and_rot(pitch: float, yaw: float, roll: float):
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    fwd = (cp * cy, cp * sy, sp)
    right = (sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp)
    up = (-cr * sp * cy - sr * sy, -cr * sp * sy + sr * cy, cr * cp)
    rm = rs.RotMat(rs.Vec(*fwd), rs.Vec(*right), rs.Vec(*up)) if rs is not None else None
    m = [[fwd[0], right[0], up[0]], [fwd[1], right[1], up[1]], [fwd[2], right[2], up[2]]]
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s]
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        q = [0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s]
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        q = [(m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s]
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        q = [(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s]
    return q, rm


def _set_carl_state(env, ball_pos, ball_vel, ball_ang, car_pos, car_vel, car_ang, car_rot, car_demoed, car_boost):
    env.apply_reset_state(
        ball_position=torch.tensor([ball_pos], dtype=torch.float32, device="cuda"),
        ball_velocity=torch.tensor([ball_vel], dtype=torch.float32, device="cuda"),
        ball_angular_velocity=torch.tensor([ball_ang], dtype=torch.float32, device="cuda"),
        car_position=torch.tensor([car_pos], dtype=torch.float32, device="cuda"),
        car_velocity=torch.tensor([car_vel], dtype=torch.float32, device="cuda"),
        car_angular_velocity=torch.tensor([car_ang], dtype=torch.float32, device="cuda"),
        car_rotation=torch.tensor([car_rot], dtype=torch.float32, device="cuda"),
        car_demoed=torch.tensor([car_demoed], dtype=torch.bool, device="cuda"),
        car_boost=torch.tensor([car_boost], dtype=torch.float32, device="cuda"),
    )


def _norm_diff(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


class SoccarSim2RealParityTests(unittest.TestCase):
    def test_ball_prediction_goal_mouth_and_crossbar(self):
        """CARL ball prediction matches live CARL ball on goal-mouth / crossbar shots."""
        env = carl.Env(
            1, 1, 1, 0,
            frameskip=1,
            game_mode="soccar",
            ball_prediction=True,
            ball_prediction_ticks=(32, 64, 120, 240, 360),
        )
        shots = [
            # Aimed at top crossbar
            ([0.0, 4200.0, 350.0], [0.0, 1800.0, 650.0], [0.0, 0.0, 0.0]),
            # Aimed at left goalpost
            ([450.0, 4200.0, 300.0], [900.0, 1800.0, 100.0], [1.0, 0.0, 0.0]),
        ]
        for bpos, bvel, bang in shots:
            _set_carl_state(
                env, bpos, bvel, bang,
                [[0.0, -3000.0, 17.01], [0.0, 3000.0, 17.01]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
                [1, 1], [0.0, 0.0],
            )
            pred = torch.from_dlpack(env.get_ball_prediction())[0, 0, 12:15].tolist()
            zero_act = torch.zeros((1, 2, 7), dtype=torch.float32, device="cuda")
            for _ in range(120):
                env.step_continuous(zero_act)
            live = torch.from_dlpack(env.get_obs())[0, 0, 0:3].tolist()
            self.assertLess(_norm_diff(pred, live), 10.0)

    def test_coupled_50_50_dual_car_hit(self):
        """Coupled PGS solver matches RocketSim on symmetric 50/50 dual hits."""
        _ensure_rocketsim()
        arena = rs.Arena(rs.GameMode.SOCCAR)
        c0 = arena.add_car(rs.Team.BLUE, rs.CarConfig(rs.CarConfig.OCTANE))
        c1 = arena.add_car(rs.Team.ORANGE, rs.CarConfig(rs.CarConfig.OCTANE))
        bs = arena.ball.get_state()
        bs.pos = rs.Vec(0.0, 0.0, 92.75)
        bs.vel = rs.Vec(0.0, 0.0, 0.0)
        bs.ang_vel = rs.Vec(0.0, 0.0, 0.0)
        arena.ball.set_state(bs)
        q0, r0 = _euler_to_quat_and_rot(0.0, 0.0, 0.0)
        q1, r1 = _euler_to_quat_and_rot(0.0, math.pi, 0.0)
        for car, pos, vel, rm in ((c0, (-220.0, 0.0, 17.01), (1600.0, 0.0, 0.0), r0),
                                  (c1, (220.0, 0.0, 17.01), (-1600.0, 0.0, 0.0), r1)):
            cs = car.get_state()
            cs.pos, cs.vel, cs.ang_vel, cs.rot_mat = rs.Vec(*pos), rs.Vec(*vel), rs.Vec(0, 0, 0), rm
            cs.is_on_ground = True
            cs.boost = 100.0
            car.set_state(cs)
        env = carl.Env(1, 1, 1, 0, frameskip=1, game_mode="soccar")
        _set_carl_state(
            env, [0.0, 0.0, 92.75], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            [[-220.0, 0.0, 17.01], [220.0, 0.0, 17.01]],
            [[1600.0, 0.0, 0.0], [-1600.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [q0, q1], [0, 0], [100.0, 100.0],
        )
        ctrl = rs.CarControls()
        ctrl.throttle = 1.0
        act = torch.tensor([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                             [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32, device="cuda")
        max_bvel_diff = 0.0
        for _ in range(16):
            c0.set_controls(ctrl)
            c1.set_controls(ctrl)
            arena.step(1)
            env.step_continuous(act)
            rs_bv = arena.ball.get_state().vel
            c_bv = torch.from_dlpack(env.get_obs())[0, 0, 3:6].tolist()
            max_bvel_diff = max(max_bvel_diff, _norm_diff(c_bv, (rs_bv.x, rs_bv.y, rs_bv.z)))
        self.assertLess(max_bvel_diff, 150.0)

    def test_turtle_autoflip_no_double_jump(self):
        """Jump pressed while auto-flipping from turtle must not trigger a double-jump."""
        _ensure_rocketsim()
        arena = rs.Arena(rs.GameMode.SOCCAR)
        c0 = arena.add_car(rs.Team.BLUE, rs.CarConfig(rs.CarConfig.OCTANE))
        c1 = arena.add_car(rs.Team.ORANGE, rs.CarConfig(rs.CarConfig.OCTANE))
        bs = arena.ball.get_state()
        bs.pos, bs.vel, bs.ang_vel = rs.Vec(2000.0, 2000.0, 92.75), rs.Vec(0, 0, 0), rs.Vec(0, 0, 0)
        arena.ball.set_state(bs)
        cs1 = c1.get_state()
        cs1.pos = rs.Vec(0.0, 3000.0, 17.01)
        c1.set_state(cs1)
        q0, r0 = _euler_to_quat_and_rot(0.0, 0.0, math.pi)
        cs = c0.get_state()
        cs.pos, cs.vel, cs.ang_vel, cs.rot_mat = rs.Vec(0.0, 0.0, 38.0), rs.Vec(0, 0, 0), rs.Vec(0, 0, 0), r0
        cs.is_on_ground = False
        c0.set_state(cs)
        env = carl.Env(1, 1, 1, 0, frameskip=1, game_mode="soccar")
        env.set_ball(
            torch.tensor([[2000.0, 2000.0, 92.75]], dtype=torch.float32, device="cuda"),
            torch.zeros((1, 3), dtype=torch.float32, device="cuda"),
            torch.zeros((1, 3), dtype=torch.float32, device="cuda"),
        )
        env.set_car(
            torch.tensor([[[0.0, 0.0, 38.0], [0.0, 3000.0, 17.01]]], dtype=torch.float32, device="cuda"),
            torch.tensor([[q0, [0.0, 0.0, 0.0, 1.0]]], dtype=torch.float32, device="cuda"),
            torch.zeros((1, 2, 3), dtype=torch.float32, device="cuda"),
            torch.zeros((1, 2, 3), dtype=torch.float32, device="cuda"),
            torch.zeros((1, 2), dtype=torch.int32, device="cuda"),
            torch.zeros((1, 2), dtype=torch.float32, device="cuda"),
        )
        idle_rs = rs.CarControls()
        idle_act = torch.zeros((1, 2, 7), dtype=torch.float32, device="cuda")
        jump_rs = rs.CarControls()
        jump_rs.jump = True
        jump_act = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                                  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32, device="cuda")
        max_pos_diff = 0.0
        for t in range(1, 101):
            press = t == 10
            c0.set_controls(jump_rs if press else idle_rs)
            arena.step(1)
            env.step_continuous(jump_act if press else idle_act)
            rp = c0.get_state().pos
            cp = torch.from_dlpack(env.get_state())[0, 9:12].tolist()
            max_pos_diff = max(max_pos_diff, _norm_diff(cp, (rp.x, rp.y, rp.z)))
        self.assertLess(max_pos_diff, 1.0)

    def test_demo_keeps_bumper_response_and_zeros_victim(self):
        """High-speed demo zeroes victim velocity while keeping bumper collision state."""
        env = carl.Env(1, 1, 1, 0, frameskip=1, game_mode="soccar")
        q0, _ = _euler_to_quat_and_rot(0.0, 0.0, 0.0)
        _set_carl_state(
            env, [2000.0, 2000.0, 92.75], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            [[-180.0, 0.0, 17.01], [0.0, 0.0, 17.01]],
            [[2300.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [q0, q0], [0, 0], [0.0, 0.0],
        )
        act = torch.tensor([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                             [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32, device="cuda")
        demoed = False
        for _ in range(15):
            env.step_continuous(act)
            st = torch.from_dlpack(env.get_state())[0].tolist()
            if st[31 + 17] > 0.5:
                demoed = True
                self.assertEqual(st[31 + 3], 0.0)
                self.assertEqual(st[31 + 4], 0.0)
                self.assertEqual(st[31 + 5], 0.0)
                self.assertGreater(st[9 + 3], 800.0)
                self.assertLess(st[9 + 3], 1500.0)
                break
        self.assertTrue(demoed)


if __name__ == "__main__":
    unittest.main()
