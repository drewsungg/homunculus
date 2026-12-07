"""Shared on-demand macOS AVFoundation camera capture via FFmpeg.

Used by physical hardware backends (such as SO-101 and Lite 6) so they share one lazy, stall-aware
capture implementation without spawning FFmpeg until the first snapshot or video stream request.
"""

from __future__ import annotations

import select
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Self

from ..models import RobotError
from ..runtime import Clock, StartupError

# ffmpeg filters that turn the sensor image clockwise by the given angle.
_ROTATE_FILTERS = {90: "transpose=1", 180: "hflip,vflip", 270: "transpose=2"}


class FFmpegCamera:
    """One capture process shared by snapshots and video, started lazily by the first request."""

    IDLE_S = 2.0
    STALE_S = 2.0
    STARTUP_S = 6.0

    def __init__(self, device: str, width: int, height: int, fps: int, clock: Clock, command: list[str]) -> None:
        self.device, self.width, self.height, self.fps = device, width, height, fps
        self._clock = clock
        self._command = command
        self._condition = threading.Condition()
        self._requested_until = 0.0
        self._closing = False
        self._latest: tuple[bytes, float] | None = None
        self._error: str | None = None
        self._thread = threading.Thread(target=self._reader, name=f"camera:{device}")

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        self._thread.join()

    def _reader(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closing or self._requested_until > self._clock.now())
                if self._closing:
                    return
            try:
                with (
                    tempfile.TemporaryFile() as stderr,
                    subprocess.Popen(self._command, stdout=subprocess.PIPE, stderr=stderr, bufsize=0) as proc,
                ):
                    try:
                        self._read_frames(proc)
                    except OSError as error:
                        stderr.seek(max(0, stderr.seek(0, 2) - 1024))
                        detail = stderr.read().decode(errors="replace").strip()
                        if detail:
                            raise OSError(f"{error}: {detail}") from error
                        raise
                    finally:
                        if proc.poll() is None:
                            proc.kill()
            except OSError as error:
                with self._condition:
                    self._error = str(error)
                    self._latest = None
                    self._requested_until = 0.0
                    self._condition.notify_all()

    def _read_frames(self, proc: subprocess.Popen[bytes]) -> None:
        stdout = proc.stdout
        if stdout is None:
            raise RuntimeError("ffmpeg stdout was not piped")
        buf = bytearray()
        last_frame = self._clock.now()
        got_frame = False
        while True:
            with self._condition:
                now = self._clock.now()
                if self._closing or now >= self._requested_until:
                    self._latest = None
                    self._condition.notify_all()
                    return
            stale_limit = self.STALE_S if got_frame else self.STARTUP_S
            if now - last_frame >= stale_limit:
                raise OSError(f"camera {self.device!r} stopped delivering fresh frames")
            ready, _, _ = select.select([stdout], [], [], 0.2)
            if not ready:
                continue
            chunk = stdout.read(65536)
            if not chunk:
                raise OSError(f"ffmpeg ended the stream for {self.device!r}")
            buf.extend(chunk)
            while True:
                start = buf.find(b"\xff\xd8")
                if start < 0:
                    del buf[:-1]  # Keep a possible JPEG marker split across reads.
                    break
                del buf[:start]
                end = buf.find(b"\xff\xd9", 2)
                if end < 0:
                    break
                frame = bytes(buf[: end + 2])
                del buf[: end + 2]
                got_frame = True
                last_frame = self._clock.now()
                with self._condition:
                    self._latest = (frame, last_frame)
                    self._condition.notify_all()

    def latest(self, timeout_s: float | None = None) -> tuple[bytes, float]:
        with self._condition:
            self._error = None
            wait_s = (self.STARTUP_S if self._latest is None else 3.0) if timeout_s is None else timeout_s
            self._requested_until = self._clock.now() + max(self.IDLE_S, wait_s)
            self._condition.notify_all()
            self._condition.wait_for(
                lambda: (
                    self._closing
                    or self._error is not None
                    or (self._latest is not None and self._clock.now() - self._latest[1] < self.STALE_S)
                ),
                timeout=wait_s,
            )
            if self._error is not None:
                raise RobotError("backend_error", self._error)
            if self._latest is None or self._clock.now() - self._latest[1] >= self.STALE_S or self._closing:
                raise RobotError("backend_error", f"camera {self.device!r} has no fresh frame")
            self._requested_until = self._clock.now() + self.IDLE_S
            return self._latest


def ffmpeg_camera_command(
    ffmpeg: str,
    device: str,
    width: int,
    height: int,
    fps: int,
    rotate: int = 0,
    trim_bottom: int = 0,
    quality: int = 5,
) -> list[str]:
    filters = ([f"crop=iw:ih-{trim_bottom}:0:0"] if trim_bottom else []) + (
        [_ROTATE_FILTERS[rotate]] if rotate else []
    )
    rotation = ["-vf", ",".join(filters)] if filters else []
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "avfoundation",
        "-framerate",
        str(fps),
        "-video_size",
        f"{width}x{height}",
        "-i",
        f"{device}:none",
        *rotation,
        "-f",
        "mjpeg",
        "-q:v",
        str(quality),
        "-",
    ]


def open_ffmpeg_camera(
    device: str,
    width: int,
    height: int,
    fps: int,
    clock: Clock,
    *,
    rotate: int = 0,
    trim_bottom: int = 0,
    quality: int = 5,
) -> FFmpegCamera:
    if sys.platform != "darwin":
        raise StartupError(f"AVFoundation camera capture currently supports macOS only (got {sys.platform!r})")
    if rotate not in (0, 90, 180, 270):
        raise StartupError(f"camera_rotate={rotate} must be 0, 90, 180 or 270")
    if trim_bottom < 0 or trim_bottom >= height:
        raise StartupError(f"trim_bottom={trim_bottom} must be in 0..{height - 1}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise StartupError("ffmpeg is required for wrist camera capture (install with `brew install ffmpeg`)")
    cmd = ffmpeg_camera_command(ffmpeg, device, width, height, fps, rotate, trim_bottom, quality=quality)
    kept_h = height - trim_bottom
    out_w, out_h = (kept_h, width) if rotate in (90, 270) else (width, kept_h)
    return FFmpegCamera(device, out_w, out_h, fps, clock, cmd)
