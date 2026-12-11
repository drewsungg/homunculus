"""A stand-in simulator for the worker: joints move toward their targets at no more than their speed limit, a
base goes exactly as commanded, and a camera returns a grey picture.

It is not physics. It exists so the backend, the wire, and the worker's loop can be run and tested on a machine
with no Isaac Sim, such as a Mac. Standard library only, and nothing newer than Python 3.10.
"""

import base64
import math
import struct
import zlib
from dataclasses import dataclass


@dataclass(frozen=True)
class _Camera:
    width: int
    height: int
    depth: bool


def _drive(config):
    """Every position-driven joint: `drive` as the backend sends it, else the [arm] and [gripper] tables."""
    if "drive" in config:
        drive = config["drive"]
        if drive["joints"] and ("lower" not in drive or "upper" not in drive):
            raise ValueError("the stub simulator reads no model: every joint table needs `lower` and `upper`")
        speeds = drive.get("max_velocity") or [1.0] * len(drive["joints"])
        return list(
            zip(drive["joints"], drive.get("lower", []), drive.get("upper", []), drive["home"], speeds, strict=True)
        )
    rows = []
    for part in ("arm", "gripper"):
        group = config.get(part)
        if group is None:
            continue
        if "lower" not in group or "upper" not in group:
            raise ValueError(f"the stub simulator reads no model: [{part}] needs `lower` and `upper`")
        speed = float(group.get("max_velocity", 1.0))
        columns = zip(group["joints"], group["lower"], group["upper"], group["home"], strict=True)
        rows += [(name, low, high, home, speed) for name, low, high, home in columns]
    return rows


class StubSim:
    name = "stub"

    def __init__(self, headless=True):
        self.versions = {"stub": "1"}

    def load(self, config):
        self._dt = float(config["physics_dt"])
        self._joints = []
        self._home = []
        for name, low, high, home, speed in _drive(config):
            self._joints.append({"name": name, "lower": float(low), "upper": float(high), "max_velocity": float(speed)})
            self._home.append(float(home))
        self._has_base = config.get("base") is not None
        pose = config.get("pose") or [0.0, 0.0, 0.0, 0.0]
        self._start = [float(pose[0]), float(pose[1]), math.radians(float(pose[3]))]
        self._cameras = {
            name: _Camera(int(camera.get("width", 640)), int(camera.get("height", 480)), bool(camera.get("depth")))
            for name, camera in (config.get("cameras") or {}).items()
        }
        self.reset()
        cameras = [{"name": name, "width": cam.width, "height": cam.height} for name, cam in self._cameras.items()]
        return {"physics_dt": self._dt, "joints": self._joints, "base": self._has_base, "cameras": cameras}

    def reset(self):
        self._time = 0.0
        self._positions = list(self._home)
        self._velocities = [0.0] * len(self._home)
        self._targets = list(self._home)
        self._pose = list(self._start)
        self._base = [0.0, 0.0, 0.0]

    def command(self, positions, velocities, base=None):
        self._targets = [float(p) for p in positions]
        if base is not None:
            self._base = [float(v) for v in base]

    def step(self):
        for i, joint in enumerate(self._joints):
            reach = joint["max_velocity"] * self._dt
            target = min(joint["upper"], max(joint["lower"], self._targets[i]))
            move = max(-reach, min(reach, target - self._positions[i]))
            self._positions[i] += move
            self._velocities[i] = move / self._dt
        if self._has_base:
            forward, left, yaw_rate = self._base
            c, s = math.cos(self._pose[2]), math.sin(self._pose[2])
            self._pose[0] += (forward * c - left * s) * self._dt
            self._pose[1] += (forward * s + left * c) * self._dt
            yaw = self._pose[2] + yaw_rate * self._dt
            self._pose[2] = math.atan2(math.sin(yaw), math.cos(yaw))
        self._time += self._dt

    def state(self):
        state = {
            "time_s": self._time,
            "positions": list(self._positions),
            "velocities": list(self._velocities),
            "efforts": [0.0] * len(self._positions),
        }
        if self._has_base:
            state["base"] = {"pose": list(self._pose), "velocity": list(self._base)}
        return state

    def capture(self, name):
        cam = self._cameras[name]
        return {
            "image": base64.b64encode(_grey_png(cam.width, cam.height)).decode("ascii"),
            "media_type": "image/png",
            "width": cam.width,
            "height": cam.height,
            "focal_px": [cam.width / 2.0, cam.width / 2.0],
            "principal_px": [cam.width / 2.0, cam.height / 2.0],
            "position_m": [self._pose[0], self._pose[1], 1.0],
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "depth": base64.b64encode(bytes(4 * cam.width * cam.height)).decode("ascii") if cam.depth else None,
            "time_s": self._time,
        }

    def set_camera(self, name, camera):
        if camera is None:
            del self._cameras[name]
            return
        self._cameras[name] = _Camera(int(camera["width"]), int(camera["height"]), bool(camera.get("depth")))

    def snapshot(self):
        return {
            "time_s": self._time,
            "positions": list(self._positions),
            "velocities": list(self._velocities),
            "targets": list(self._targets),
            "pose": list(self._pose),
            "base": list(self._base),
        }

    def restore(self, snap):
        if len(snap["positions"]) != len(self._positions):
            raise ValueError("the snapshot is of another robot")
        self._time = float(snap["time_s"])
        self._positions, self._velocities = list(snap["positions"]), list(snap["velocities"])
        self._targets, self._pose, self._base = list(snap["targets"]), list(snap["pose"]), list(snap["base"])

    def perturb(self, kind, params):
        if kind != "move" or params.get("body") != "robot":
            raise ValueError("the stub can only `move` the `robot`")
        self._pose[0], self._pose[1] = float(params["position_m"][0]), float(params["position_m"][1])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        pass


def _grey_png(width, height):
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    rows = (b"\x00" + b"\x80" * width) * height
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)  # 8-bit greyscale
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
