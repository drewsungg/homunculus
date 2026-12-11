import numpy as np

from isaacsim import _require_app, _state

_require_app(__name__)

# The Franka's nine joints, deliberately not in the order a config lists them, so that an index mix-up shows.
_FRANKA = {
    "panda_finger_joint2": (0.0, 0.04, 0.2),
    "panda_joint7": (-2.8973, 2.8973, 2.61),
    "panda_joint6": (-0.0175, 3.7525, 2.61),
    "panda_joint5": (-2.8973, 2.8973, 2.61),
    "panda_joint4": (-3.0718, -0.0698, 2.175),
    "panda_joint3": (-2.8973, 2.8973, 2.175),
    "panda_joint2": (-1.7628, 1.7628, 2.175),
    "panda_joint1": (-2.8973, 2.8973, 2.175),
    "panda_finger_joint1": (0.0, 0.04, 0.2),
}
_DOF = np.dtype(
    [
        ("type", "i4"),
        ("hasLimits", "?"),
        ("lower", "f4"),
        ("upper", "f4"),
        ("driveMode", "i4"),
        ("maxVelocity", "f4"),
        ("maxEffort", "f4"),
        ("stiffness", "f4"),
        ("damping", "f4"),
    ]
)


class SingleArticulation:
    def __init__(self, prim_path, name="articulation", **kwargs):
        if prim_path not in [path for _, path in _state["references"]]:
            raise ValueError(f"no prim at {prim_path}")
        self.name = name
        self._names = list(_FRANKA)
        self._default = None
        self._positions = None  # physics has not started: nothing to read yet

    def _require_physics(self):
        if self._positions is None:
            raise RuntimeError("the articulation is not initialized; call world.reset() first")

    def _reset(self):
        count = len(self._names)
        self._positions = np.zeros(count) if self._default is None else self._default.copy()
        self._velocities = np.zeros(count)
        self._targets = self._positions.copy()

    def _step(self, dt):
        low = np.array([_FRANKA[name][0] for name in self._names])
        high = np.array([_FRANKA[name][1] for name in self._names])
        reach = np.array([_FRANKA[name][2] for name in self._names]) * dt
        move = np.clip(np.clip(self._targets, low, high) - self._positions, -reach, reach)
        self._positions = self._positions + move
        self._velocities = move / dt

    @property
    def num_dof(self):
        self._require_physics()
        return len(self._names)

    @property
    def dof_names(self):
        self._require_physics()
        return list(self._names)

    @property
    def dof_properties(self):
        self._require_physics()
        properties = np.zeros(len(self._names), dtype=_DOF)
        for index, name in enumerate(self._names):
            low, high, speed = _FRANKA[name]
            properties[index] = (0, True, low, high, 1, speed, 87.0, 400.0, 40.0)
        return properties

    def _pick(self, values, joint_indices):
        self._require_physics()
        return values.copy() if joint_indices is None else values[np.asarray(joint_indices)]

    def get_joint_positions(self, joint_indices=None):
        return self._pick(self._positions, joint_indices)

    def get_joint_velocities(self, joint_indices=None):
        return self._pick(self._velocities, joint_indices)

    def get_measured_joint_efforts(self, joint_indices=None):
        return self._pick(np.zeros(len(self._names)), joint_indices)

    def get_articulation_controller(self):
        return self  # the real one is a separate object; only its gains are asked for

    def get_gains(self):
        return np.full(self.num_dof, 400.0), np.full(self.num_dof, 40.0)

    def set_gains(self, kps=None, kds=None):
        self._gains = (kps, kds)

    def set_joints_default_state(self, positions=None, velocities=None, efforts=None):
        if positions is not None:
            self._default = np.array(positions, dtype=float)

    def apply_action(self, control_actions):
        self._require_physics()
        indices = control_actions.joint_indices
        if control_actions.joint_positions is not None:
            if indices is None:
                self._targets = np.array(control_actions.joint_positions, dtype=float)
            else:
                self._targets[np.asarray(indices)] = control_actions.joint_positions
