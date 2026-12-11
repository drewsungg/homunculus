"""Pure-NumPy Unitree G1 12-leg LSTM walking policy and reference-pose tracker.

Zero PyTorch and zero ONNX Runtime dependencies: loads weights exported from Unitree's
BSD-3-Clause `unitree_rl_gym` TorchScript checkpoint (`motion.npz`, 126 KB) and runs
the single-layer LSTM + Linear/ELU/Linear actor directly in float32 NumPy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_POLICY = Path(__file__).parent / "policies" / "motion.npz"

LEG_JOINTS: tuple[str, ...] = tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
)
WAIST_JOINTS: tuple[str, ...] = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")

LEG_KP = np.array([100.0, 100.0, 100.0, 150.0, 40.0, 40.0] * 2, dtype=np.float64)
LEG_KD = np.array([2.0, 2.0, 2.0, 4.0, 2.0, 2.0] * 2, dtype=np.float64)
LEG_STANCE = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2, dtype=np.float64)

CONTROL_DT = 0.02
GAIT_PERIOD_S = 0.8
ACTION_SCALE = 0.25
POSE_GAIN = np.array([1.5, 1.5, 2.0], dtype=np.float64)
BIAS_GAIN = 0.5
CMD_LIMIT = np.array([0.8, 0.5, 1.2], dtype=np.float64)
SLACK_LIMIT = np.array([0.12, 0.12, 0.18], dtype=np.float64)


@dataclass
class WalkMemory:
    action: np.ndarray = field(default_factory=lambda: np.zeros(12, dtype=np.float32))
    h: np.ndarray = field(default_factory=lambda: np.zeros((1, 64), dtype=np.float32))
    c: np.ndarray = field(default_factory=lambda: np.zeros((1, 64), dtype=np.float32))
    reference: np.ndarray | None = None
    bias: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    prev_want: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    clock: float = 0.0
    steps: int = 0


class UnitreeWalkPolicy:
    """Pure-NumPy runner for Unitree's 12-leg G1 walking policy with drift-canceling pose feedback."""

    def __init__(self, weights_path: Path = DEFAULT_POLICY) -> None:
        raw = np.load(weights_path)
        self._w_ih_t = np.ascontiguousarray(raw["memory.weight_ih_l0"].astype(np.float32).T)
        self._b_ih = np.ascontiguousarray(raw["memory.bias_ih_l0"].astype(np.float32))
        self._w_hh_t = np.ascontiguousarray(raw["memory.weight_hh_l0"].astype(np.float32).T)
        self._b_hh = np.ascontiguousarray(raw["memory.bias_hh_l0"].astype(np.float32))
        self._a0_w_t = np.ascontiguousarray(raw["actor.0.weight"].astype(np.float32).T)
        self._a0_b = np.ascontiguousarray(raw["actor.0.bias"].astype(np.float32))
        self._a2_w_t = np.ascontiguousarray(raw["actor.2.weight"].astype(np.float32).T)
        self._a2_b = np.ascontiguousarray(raw["actor.2.bias"].astype(np.float32))
        self._hidden_dim = int(raw["hidden_state"].shape[-1])
        self.memory = self.fresh_memory()

    def fresh_memory(self) -> WalkMemory:
        return WalkMemory(
            action=np.zeros(12, dtype=np.float32),
            h=np.zeros((1, self._hidden_dim), dtype=np.float32),
            c=np.zeros((1, self._hidden_dim), dtype=np.float32),
        )

    def reset(self) -> None:
        self.memory = self.fresh_memory()

    def _infer(self, obs: np.ndarray) -> np.ndarray:
        mem = self.memory
        x = obs.reshape(1, -1).astype(np.float32, copy=False)
        gates = x @ self._w_ih_t + self._b_ih + mem.h @ self._w_hh_t + self._b_hh
        hdim = self._hidden_dim
        i = 1.0 / (1.0 + np.exp(-gates[:, 0:hdim]))
        f = 1.0 / (1.0 + np.exp(-gates[:, hdim : 2 * hdim]))
        g = np.tanh(gates[:, 2 * hdim : 3 * hdim])
        o = 1.0 / (1.0 + np.exp(-gates[:, 3 * hdim : 4 * hdim]))
        c_new = f * mem.c + i * g
        h_new = o * np.tanh(c_new)
        mem.h = h_new
        mem.c = c_new
        z = h_new @ self._a0_w_t + self._a0_b
        z = np.where(z > 0.0, z, np.expm1(z))
        out = z @ self._a2_w_t + self._a2_b
        return out.reshape(-1)

    def compute_leg_targets(
        self,
        *,
        pose_xy_yaw: np.ndarray,
        ang_vel_body: np.ndarray,
        gravity_body: np.ndarray,
        leg_q: np.ndarray,
        leg_v: np.ndarray,
        want_vel: np.ndarray,
    ) -> np.ndarray:
        """Compute 12 leg position targets (rad) for one 50 Hz policy step."""
        mem = self.memory
        if mem.reference is None:
            mem.reference = pose_xy_yaw.astype(np.float64).copy()
        # Reset reference slack when braking to zero or reversing direction so the inner
        # pose-tracker overcomes low-speed deadzone without fighting outer PlanarMoveJudge braking.
        was_moving = float(np.linalg.norm(mem.prev_want[:2])) > 0.02 or abs(float(mem.prev_want[2])) > 0.02
        is_moving = float(np.linalg.norm(want_vel[:2])) > 0.02 or abs(float(want_vel[2])) > 0.02
        reversed_dir = float(np.dot(want_vel[:2], mem.prev_want[:2])) < -1e-4 or (
            want_vel[2] * mem.prev_want[2] < -1e-4
        )
        if (was_moving and not is_moving) or reversed_dir:
            mem.reference[:] = pose_xy_yaw
            mem.bias *= 0.25
        mem.prev_want = want_vel.astype(np.float64).copy()

        ref = mem.reference
        c, s = math.cos(float(ref[2])), math.sin(float(ref[2]))
        ref += (
            np.array([c * want_vel[0] - s * want_vel[1], s * want_vel[0] + c * want_vel[1], want_vel[2]]) * CONTROL_DT
        )
        c, s = math.cos(float(pose_xy_yaw[2])), math.sin(float(pose_xy_yaw[2]))
        dx = float(ref[0] - pose_xy_yaw[0])
        dy = float(ref[1] - pose_xy_yaw[1])
        turn = (float(ref[2] - pose_xy_yaw[2]) + math.pi) % (2.0 * math.pi) - math.pi
        error = np.clip(
            np.array([c * dx + s * dy, -s * dx + c * dy, turn], dtype=np.float64), -SLACK_LIMIT, SLACK_LIMIT
        )
        ref[0] = pose_xy_yaw[0] + c * error[0] - s * error[1]
        ref[1] = pose_xy_yaw[1] + s * error[0] + c * error[1]
        ref[2] = pose_xy_yaw[2] + error[2]
        mem.bias = np.clip(mem.bias + BIAS_GAIN * error * CONTROL_DT, -0.25, 0.25)
        command = np.clip(want_vel + POSE_GAIN * error + mem.bias, -CMD_LIMIT, CMD_LIMIT)

        mem.clock += CONTROL_DT
        phase = 2.0 * math.pi * (mem.clock % GAIT_PERIOD_S) / GAIT_PERIOD_S
        obs = np.concatenate(
            [
                ang_vel_body * 0.25,
                gravity_body,
                command * np.array([2.0, 2.0, 0.25]),
                leg_q - LEG_STANCE,
                leg_v * 0.05,
                mem.action,
                np.array([math.sin(phase), math.cos(phase)], dtype=np.float64),
            ]
        ).astype(np.float32)
        mem.action = self._infer(obs)
        return mem.action.astype(np.float64) * ACTION_SCALE + LEG_STANCE
