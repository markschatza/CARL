"""RocketSim parity tests for runtime per-car hitbox support (octane / dominus)."""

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
HAS_ROCKETSIM = rs is not None and (MESH_ROOT / "soccar").is_dir() and (MESH_ROOT / "hoops").is_dir()
_RS_INITIALIZED = False


def _ensure_rocketsim():
    global _RS_INITIALIZED
    if not HAS_ROCKETSIM:
        raise unittest.SkipTest("RocketSim with collision meshes is not available")
    if not _RS_INITIALIZED:
        try:
            rs.init(str(MESH_ROOT))
        except RuntimeError as exc:
            if "already inited" not in str(exc).lower():
                raise
        _RS_INITIALIZED = True


def _rs_rot_to_quat(rot):
    m = [
        [rot.forward.x, rot.right.x, rot.up.x],
        [rot.forward.y, rot.right.y, rot.up.y],
        [rot.forward.z, rot.right.z, rot.up.z],
    ]
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return [(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s]
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        return [0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s]
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        return [(m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s]
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
    return [(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s]


def _to_act(ctrl):
    horiz = float(ctrl.get("steer", ctrl.get("yaw", 0.0)))
    return [
        horiz,
        float(ctrl.get("pitch", 0.0)),
        float(ctrl.get("throttle", 0.0)),
        1.0 if ctrl.get("handbrake", False) else 0.0,
        1.0 if ctrl.get("boost", False) else 0.0,
        float(ctrl.get("roll", 0.0)),
        1.0 if ctrl.get("jump", False) else 0.0,
    ]


def _set_pose(obj, pos, vel=(0.0, 0.0, 0.0), ang=(0.0, 0.0, 0.0), yaw=0.0, boost=100.0):
    st = obj.get_state()
    st.pos = rs.Vec(*pos)
    st.vel = rs.Vec(*vel)
    st.ang_vel = rs.Vec(*ang)
    if hasattr(st, "boost"):
        st.boost = boost
        cy, sy = math.cos(yaw), math.sin(yaw)
        st.rot_mat = rs.RotMat(rs.Vec(cy, sy, 0.0), rs.Vec(-sy, cy, 0.0), rs.Vec(0.0, 0.0, 1.0))
    obj.set_state(st)


def _run_parity(mode, blue_hb, orange_hb, init_fn, ctrl_fn, ticks):
    _ensure_rocketsim()
    rs_mode = rs.GameMode.HOOPS if mode == "hoops" else rs.GameMode.SOCCAR
    hb_map = {"octane": rs.CarConfig.OCTANE, "dominus": rs.CarConfig.DOMINUS}
    arena = rs.Arena(rs_mode)
    c0 = arena.add_car(rs.Team.BLUE, rs.CarConfig(hb_map[blue_hb]))
    c1 = arena.add_car(rs.Team.ORANGE, rs.CarConfig(hb_map[orange_hb]))
    init_fn(arena, c0, c1)

    env = carl.Env(
        1, 1, 1, 42,
        frameskip=1,
        game_mode=mode,
        blue_hitbox=blue_hb,
        orange_hitbox=orange_hb,
    )
    bs, s0, s1 = arena.ball.get_state(), c0.get_state(), c1.get_state()
    env.apply_reset_state(
        ball_position=torch.tensor([[bs.pos.x, bs.pos.y, bs.pos.z]], dtype=torch.float32, device="cuda"),
        ball_velocity=torch.tensor([[bs.vel.x, bs.vel.y, bs.vel.z]], dtype=torch.float32, device="cuda"),
        ball_angular_velocity=torch.tensor([[bs.ang_vel.x, bs.ang_vel.y, bs.ang_vel.z]], dtype=torch.float32, device="cuda"),
        car_position=torch.tensor(
            [[[s0.pos.x, s0.pos.y, s0.pos.z], [s1.pos.x, s1.pos.y, s1.pos.z]]],
            dtype=torch.float32,
            device="cuda",
        ),
        car_rotation=torch.tensor(
            [[_rs_rot_to_quat(s0.rot_mat), _rs_rot_to_quat(s1.rot_mat)]],
            dtype=torch.float32,
            device="cuda",
        ),
        car_velocity=torch.tensor(
            [[[s0.vel.x, s0.vel.y, s0.vel.z], [s1.vel.x, s1.vel.y, s1.vel.z]]],
            dtype=torch.float32,
            device="cuda",
        ),
        car_angular_velocity=torch.tensor(
            [[[s0.ang_vel.x, s0.ang_vel.y, s0.ang_vel.z], [s1.ang_vel.x, s1.ang_vel.y, s1.ang_vel.z]]],
            dtype=torch.float32,
            device="cuda",
        ),
        car_demoed=torch.zeros((1, 2), dtype=torch.bool, device="cuda"),
        car_boost=torch.tensor([[s0.boost, s1.boost]], dtype=torch.float32, device="cuda"),
    )
    torch.cuda.synchronize()

    max_car_pos = [0.0, 0.0]
    max_car_vel = [0.0, 0.0]
    max_ball_pos = 0.0
    for t in range(ticks):
        u0, u1 = ctrl_fn(t)
        c0.set_controls(rs.CarControls(**u0))
        c1.set_controls(rs.CarControls(**u1))
        arena.step(1)
        env.step_continuous(torch.tensor([[_to_act(u0), _to_act(u1)]], dtype=torch.float32, device="cuda"))
        torch.cuda.synchronize()

        st = torch.from_dlpack(env.get_state())[0].cpu()
        rb = arena.ball.get_state()
        max_ball_pos = max(max_ball_pos, math.dist(st[0:3].tolist(), [rb.pos.x, rb.pos.y, rb.pos.z]))
        for i, rc in enumerate((c0.get_state(), c1.get_state())):
            off = 9 + i * 22
            max_car_pos[i] = max(max_car_pos[i], math.dist(st[off : off + 3].tolist(), [rc.pos.x, rc.pos.y, rc.pos.z]))
            max_car_vel[i] = max(max_car_vel[i], math.dist(st[off + 3 : off + 6].tolist(), [rc.vel.x, rc.vel.y, rc.vel.z]))

    return max_car_pos, max_car_vel, max_ball_pos, arena.ball.get_state()


class TestHitboxParity(unittest.TestCase):
    def test_validation_rejects_invalid_hitbox(self):
        with self.assertRaises(ValueError):
            carl.Env(1, 1, 1, 42, blue_hitbox="fennec")
        with self.assertRaises(ValueError):
            carl.Env(1, 1, 1, 42, orange_hitbox="merc")
        with self.assertRaises(ValueError):
            carl.Env(1, 1, 1, 42, blue_hitbox=99)
        with self.assertRaises(TypeError):
            carl.Env(1, 1, 1, 42, blue_hitbox=True)
        # Exported integer constants and mixed-case strings are accepted.
        carl.Env(1, 1, 1, 42, blue_hitbox=carl.HITBOX_DOMINUS, orange_hitbox=carl.HITBOX_OCTANE)
        carl.Env(1, 1, 1, 42, blue_hitbox="Dominus", orange_hitbox="OCTANE")

    def test_rest_and_drive_parity(self):
        for hb in ("octane", "dominus"):
            pos_err, vel_err, _, _ = _run_parity(
                "soccar", hb, hb,
                lambda a, c0, c1: (
                    _set_pose(c0, (0, -2000, 17)),
                    _set_pose(c1, (0, 2000, 17)),
                    _set_pose(a.ball, (0, 0, 93.15)),
                ),
                lambda t: (
                    {"throttle": 1.0, "steer": 0.4 if t > 40 else 0.0, "boost": True},
                    {"throttle": 1.0, "steer": -0.3 if t > 50 else 0.0},
                ),
                ticks=120,
            )
            self.assertLess(max(pos_err), 0.05, msg=f"{hb} pos_err={pos_err}")
            self.assertLess(max(vel_err), 0.5, msg=f"{hb} vel_err={vel_err}")

    def test_aerial_torque_and_dodge_parity(self):
        for hb in ("octane", "dominus"):
            pos_err, _, _, _ = _run_parity(
                "soccar", hb, hb,
                lambda a, c0, c1: (
                    _set_pose(c0, (0, -1000, 600)),
                    _set_pose(c1, (0, 1000, 600)),
                    _set_pose(a.ball, (0, 0, 1000)),
                ),
                lambda t: (
                    {"pitch": 0.8, "yaw": -0.5, "roll": 0.7, "boost": True},
                    {"pitch": -0.6, "yaw": 0.9, "roll": -0.4},
                ),
                ticks=100,
            )
            self.assertLess(max(pos_err), 0.05, msg=f"{hb} aerial pos_err={pos_err}")

        pos_err, _, _, _ = _run_parity(
            "soccar", "dominus", "dominus",
            lambda a, c0, c1: (
                _set_pose(c0, (0, -2000, 17), (800, 0, 0)),
                _set_pose(c1, (0, 2000, 17), (-800, 0, 0)),
                _set_pose(a.ball, (0, 0, 93.15)),
            ),
            lambda t: (
                {"throttle": 1.0, "jump": (t < 6 or 15 <= t < 18), "pitch": -1.0 if t >= 15 else 0.0},
                {"throttle": 1.0, "jump": (t < 6)},
            ),
            ticks=90,
        )
        self.assertLess(max(pos_err), 0.5, msg=f"dominus dodge pos_err={pos_err}")

    def test_ball_hit_parity_soccar_and_hoops(self):
        ball_x = {}
        for hb in ("octane", "dominus"):
            pos_err, _, ball_err, rb = _run_parity(
                "soccar", hb, hb,
                lambda a, c0, c1: (
                    _set_pose(c0, (-300, 0, 17), (1200, 0, 0), yaw=0.0),
                    _set_pose(c1, (1500, 1000, 17), yaw=math.pi),
                    _set_pose(a.ball, (0, 0, 93.15)),
                ),
                lambda t: ({"throttle": 1.0, "boost": True}, {}),
                ticks=60,
            )
            self.assertLess(max(pos_err), 0.5)
            self.assertLess(ball_err, 5.0)
            ball_x[hb] = rb.pos.x
        # Longer Dominus hitbox produces a distinct ball touch from Octane.
        self.assertGreater(abs(ball_x["octane"] - ball_x["dominus"]), 5.0)

        for hb in ("octane", "dominus"):
            pos_err, _, ball_err, _ = _run_parity(
                "hoops", hb, hb,
                lambda a, c0, c1: (
                    _set_pose(c0, (-300, 0, 17), (1200, 0, 0), yaw=0.0),
                    _set_pose(c1, (1500, 1000, 17), yaw=math.pi),
                    _set_pose(a.ball, (0, 0, 98.37)),
                ),
                lambda t: ({"throttle": 1.0, "boost": True}, {}),
                ticks=60,
            )
            self.assertLess(max(pos_err), 0.5)
            self.assertLess(ball_err, 50.0)

    def test_car_car_collision_mixed_and_same(self):
        for blue_hb, orange_hb in (("octane", "octane"), ("dominus", "dominus"), ("dominus", "octane")):
            pos_err, _, ball_err, _ = _run_parity(
                "soccar", blue_hb, orange_hb,
                lambda a, c0, c1: (
                    _set_pose(c0, (-250, 0, 17), (1000, 0, 0), yaw=0.0),
                    _set_pose(c1, (250, 0, 17), (-1000, 0, 0), yaw=math.pi),
                    _set_pose(a.ball, (0, 2000, 93.15)),
                ),
                lambda t: ({"throttle": 1.0}, {"throttle": 1.0}),
                ticks=60,
            )
            self.assertLess(max(pos_err), 10.0, msg=f"{blue_hb} vs {orange_hb} pos_err={pos_err}")
            self.assertLess(ball_err, 0.01)

    def test_runtime_per_car_hitbox_mask_matches_static_envs(self):
        dev = torch.device("cuda:0")
        # 4 sims covering all (blue, orange) hitbox combos in one env.
        combos = [
            (carl.HITBOX_OCTANE, carl.HITBOX_OCTANE),
            (carl.HITBOX_DOMINUS, carl.HITBOX_DOMINUS),
            (carl.HITBOX_DOMINUS, carl.HITBOX_OCTANE),
            (carl.HITBOX_OCTANE, carl.HITBOX_DOMINUS),
        ]
        dyn = carl.Env(n_sim=4, n_blue=1, n_orange=1, seed=7, frameskip=1, game_mode="soccar")
        # Default getter matches octane/octane.
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(
            torch.from_dlpack(dyn.get_car_hitboxes()).cpu(),
            torch.zeros((4, 2), dtype=torch.uint8),
        ))
        # Input validation: wrong dtype / shape / device / invalid hitbox ID.
        with self.assertRaises(TypeError):
            dyn.set_car_hitboxes(torch.zeros((4, 2), dtype=torch.int32, device=dev))
        with self.assertRaises(ValueError):
            dyn.set_car_hitboxes(torch.zeros((3, 2), dtype=torch.uint8, device=dev))
        with self.assertRaises(ValueError):
            dyn.set_car_hitboxes(torch.zeros((4, 2), dtype=torch.uint8).__dlpack__())
        bad_vals = torch.tensor([[0, 2], [0, 0], [0, 0], [0, 0]], dtype=torch.uint8, device=dev)
        with self.assertRaises(ValueError):
            dyn.set_car_hitboxes(bad_vals)
        # Rejected call must not mutate existing hitboxes.
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(
            torch.from_dlpack(dyn.get_car_hitboxes()).cpu(),
            torch.zeros((4, 2), dtype=torch.uint8),
        ))

        # Capture the step graph under octane/octane first, then mutate hitboxes at runtime
        # without resetting the graph and prove the already-captured graph reads the new hitboxes.
        zero_act = torch.zeros((4, 2, 7), dtype=torch.float32, device=dev)
        dyn.step_continuous(zero_act)
        dyn.step_continuous(zero_act)

        mask = torch.tensor(combos, dtype=torch.uint8, device=dev)
        dyn.set_car_hitboxes(mask)
        dyn.reset()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(torch.from_dlpack(dyn.get_car_hitboxes()).cpu(), mask.cpu()))

        # Set identical ball-hit pose across all 4 sims and compare each sim against a static env.
        ball_pos = torch.tensor([[0.0, 0.0, 93.15]] * 4, dtype=torch.float32, device=dev)
        ball_vel = torch.zeros((4, 3), dtype=torch.float32, device=dev)
        ball_ang = torch.zeros((4, 3), dtype=torch.float32, device=dev)
        car_pos = torch.tensor(
            [[[-300.0, 0.0, 17.0], [300.0, 0.0, 17.0]]] * 4, dtype=torch.float32, device=dev
        )
        car_rot = torch.tensor(
            [[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]]] * 4, dtype=torch.float32, device=dev
        )
        car_vel = torch.tensor(
            [[[1200.0, 0.0, 0.0], [-1200.0, 0.0, 0.0]]] * 4, dtype=torch.float32, device=dev
        )
        car_ang = torch.zeros((4, 2, 3), dtype=torch.float32, device=dev)
        demoed = torch.zeros((4, 2), dtype=torch.bool, device=dev)
        boost = torch.full((4, 2), 100.0, dtype=torch.float32, device=dev)
        dyn.apply_reset_state(ball_pos, ball_vel, ball_ang, car_pos, car_rot, car_vel, car_ang, demoed, boost)

        act_step = torch.tensor(
            [[[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]]] * 4,
            dtype=torch.float32,
            device=dev,
        )
        for _ in range(60):
            dyn.step_continuous(act_step)
        torch.cuda.synchronize()
        dyn_state = torch.from_dlpack(dyn.get_state()).clone().cpu()

        for i, (bh, oh) in enumerate(combos):
            ref = carl.Env(
                n_sim=4, n_blue=1, n_orange=1, seed=7, frameskip=1,
                game_mode="soccar", blue_hitbox=bh, orange_hitbox=oh,
            )
            ref.apply_reset_state(ball_pos, ball_vel, ball_ang, car_pos, car_rot, car_vel, car_ang, demoed, boost)
            for _ in range(60):
                ref.step_continuous(act_step)
            torch.cuda.synchronize()
            ref_state = torch.from_dlpack(ref.get_state()).clone().cpu()
            self.assertTrue(
                torch.equal(dyn_state[i], ref_state[i]),
                msg=f"sim {i} ({bh}, {oh}) diverged from static env: max_diff={(dyn_state[i] - ref_state[i]).abs().max().item()}",
            )
        # Verify asymmetric sims (2 vs 3) actually produced distinct trajectories.
        self.assertGreater((dyn_state[2] - dyn_state[3]).abs().max().item(), 1.0)

        # Mid-episode mutation without reset: start octane, step 10 ticks, switch to dominus mid-flight.
        mid_dyn = carl.Env(n_sim=1, n_blue=1, n_orange=1, seed=9, frameskip=1, game_mode="soccar")
        mid_ref = carl.Env(n_sim=1, n_blue=1, n_orange=1, seed=9, frameskip=1, game_mode="soccar")
        mid_dyn.apply_reset_state(
            ball_pos[:1], ball_vel[:1], ball_ang[:1],
            car_pos[:1], car_rot[:1], car_vel[:1], car_ang[:1], demoed[:1], boost[:1],
        )
        mid_ref.apply_reset_state(
            ball_pos[:1], ball_vel[:1], ball_ang[:1],
            car_pos[:1], car_rot[:1], car_vel[:1], car_ang[:1], demoed[:1], boost[:1],
        )
        for _ in range(10):
            mid_dyn.step_continuous(act_step[:1])
            mid_ref.step_continuous(act_step[:1])
        # Switch car 0 to Dominus right before ball impact, without calling reset().
        mid_dyn.set_car_hitboxes(torch.tensor([[1, 0]], dtype=torch.uint8, device=dev))
        for _ in range(50):
            mid_dyn.step_continuous(act_step[:1])
            mid_ref.step_continuous(act_step[:1])
        torch.cuda.synchronize()
        mid_dyn_s = torch.from_dlpack(mid_dyn.get_state()).clone().cpu()
        mid_ref_s = torch.from_dlpack(mid_ref.get_state()).clone().cpu()
        self.assertGreater((mid_dyn_s - mid_ref_s).abs().max().item(), 5.0)

    def test_runtime_per_car_hitbox_mask_hoops_2v2_and_asymmetric_teams(self):
        dev = torch.device("cuda:0")
        # 2v2 Hoops with per-car mixed hitboxes across both teams.
        env_hoops = carl.Env(n_sim=2, n_blue=2, n_orange=2, seed=11, frameskip=1, game_mode="hoops")
        mask_hoops = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=torch.uint8, device=dev)
        env_hoops.set_car_hitboxes(mask_hoops)
        env_hoops.reset()
        act_hoops = torch.zeros((2, 4, 7), dtype=torch.float32, device=dev)
        act_hoops[:, :, 2] = 1.0
        for _ in range(20):
            env_hoops.step_continuous(act_hoops)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(torch.from_dlpack(env_hoops.get_car_hitboxes()).cpu(), mask_hoops.cpu()))

        # Asymmetric team size (1v2 Soccar).
        env_1v2 = carl.Env(n_sim=2, n_blue=1, n_orange=2, seed=13, frameskip=1, game_mode="soccar")
        mask_1v2 = torch.tensor([[1, 0, 0], [0, 1, 1]], dtype=torch.uint8, device=dev)
        env_1v2.set_car_hitboxes(mask_1v2)
        env_1v2.reset()
        act_1v2 = torch.zeros((2, 3, 7), dtype=torch.float32, device=dev)
        for _ in range(10):
            env_1v2.step_continuous(act_1v2)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(torch.from_dlpack(env_1v2.get_car_hitboxes()).cpu(), mask_1v2.cpu()))


if __name__ == "__main__":
    unittest.main()
