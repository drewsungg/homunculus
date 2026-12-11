"""The wire between the backend and its simulator worker: one JSON object per line, over a local TCP socket.

Both sides import this file, and the worker runs under the simulator's Python, so it uses the standard library
only and nothing newer than Python 3.10.

The backend listens on 127.0.0.1 and starts the worker, which connects back and says hello with the token it was
given in its environment. From then on the backend asks and the worker answers, one answer per request:

    load     {"config": {...}}        -> {"physics_dt", "joints": [{"name", "lower", "upper", "max_velocity"}],
                                          "base": whether there is a planar base, "cameras": [{"name", "width",
                                          "height"}], "state"}
    step     {"steps": [{"positions": [...], "velocities": [...], "base": [forward, left, yaw_rate]}, ...]}
                                      -> {"states": [state after each step], "state": the last one}
    reset    {}                       -> {"state"}
    capture  {"camera": name}         -> {"image": base64, "media_type", "width", "height", "focal_px",
                                          "principal_px", "position_m", "orientation_xyzw", "time_s"}
    close    {}                       -> {}

A state is {"time_s", "positions", "velocities", "efforts"}, and with a base also "base": {"pose": [x_m, y_m,
yaw_rad] in the world, "velocity": [forward_m_s, left_m_s, yaw_rate_rad_s] in the base's heading frame}. Every
list of joint values is in the order of `joints` in the answer to load. A step's "base" is only sent to a robot
with a base. A picture's pose is the camera's in the world, with optical axes: x right, y down, z forward. An
answer carries "ok": true, or "ok": false and an "error" for a person to read.

The config is a robot config file as parsed, with file paths made absolute, and "drive": {"joints", "home", and
"lower", "upper", "max_velocity" where the file gives them}: every position-driven joint, in wire order.
"""

import contextlib
import json
import socket

VERSION = 1
TOKEN_ENV = "HOMUNCULUS_ISAACSIM_TOKEN"


class Closed(ConnectionError):
    """The other side closed the connection."""


class Channel:
    """JSON lines over a connected socket."""

    def __init__(self, sock):
        self._sock = sock
        self._reader = sock.makefile("rb")

    def settimeout(self, seconds):
        self._sock.settimeout(seconds)

    def send(self, message):
        self._sock.sendall(json.dumps(message, separators=(",", ":")).encode() + b"\n")

    def receive(self):
        line = self._reader.readline()
        if not line:
            raise Closed("the connection was closed")
        return json.loads(line)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def abort(self):
        """Wake any thread blocked in send() or receive() without contending on the buffered reader."""
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self._sock.close()

    def close(self):
        self.abort()
        with contextlib.suppress(OSError, RuntimeError, ValueError):
            self._reader.close()
