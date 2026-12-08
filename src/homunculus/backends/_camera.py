"""Shared on-demand macOS AVFoundation camera capture via FFmpeg.

Used by physical hardware backends (such as SO-101 and Lite 6) so they share one lazy, stall-aware
capture implementation without spawning FFmpeg until the first snapshot or video stream request.
"""

from __future__ import annotations

import contextlib
import io
import select
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, Self

from ..cameras import CameraDevice, CameraRig, ResolvedCamera, merge_camera_rigs, resolve_camera
from ..kinematics import resolve_transform
from ..models import CameraCalibration, CameraImage, FrameTransform, Pose, RobotError, SensorInfo
from ..runtime import Clock, Frame, StartupError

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


# --------------------------------------------------------------------------
# Multi-Camera Hardware Capture, Undistortion & Unified CameraSet
# --------------------------------------------------------------------------


class CameraSource(Protocol):
    """Minimal frame source implemented by FFmpegCamera, hardware wrappers, and unit test fakes."""

    device: str
    width: int
    height: int

    def latest(self, timeout_s: float = 3.0) -> tuple[bytes, float]: ...


def _ffmpeg_filters(rotate: int, trim_bottom: int) -> list[str]:
    filters = ([f"crop=iw:ih-{trim_bottom}:0:0"] if trim_bottom else []) + (
        [_ROTATE_FILTERS[rotate]] if rotate else []
    )
    return ["-vf", ",".join(filters)] if filters else []


def open_camera_device(
    device: CameraDevice,
    resolution: tuple[int, int],
    clock: Clock,
) -> FFmpegCamera:
    """Open a physical camera described by `CameraDevice` (`avfoundation`, `v4l2`, `rtsp`, etc.)."""
    raw_w, raw_h = tuple(device.capture_resolution) if device.capture_resolution is not None else resolution
    if device.driver == "avfoundation":
        return open_ffmpeg_camera(
            device.source,
            raw_w,
            raw_h,
            device.fps,
            clock,
            rotate=device.rotate_deg,
            trim_bottom=device.trim_bottom_px,
            quality=device.quality,
        )
    if device.driver in ("v4l2", "rtsp"):
        if device.trim_bottom_px < 0 or device.trim_bottom_px >= raw_h:
            raise StartupError(f"trim_bottom_px={device.trim_bottom_px} must be in 0..{raw_h - 1}")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise StartupError("ffmpeg is required for camera capture")
        vf = _ffmpeg_filters(device.rotate_deg, device.trim_bottom_px)
        if device.driver == "v4l2":
            if sys.platform != "linux":
                raise StartupError(f"v4l2 camera capture requires Linux (got {sys.platform!r})")
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "v4l2",
                "-framerate",
                str(device.fps),
                "-video_size",
                f"{raw_w}x{raw_h}",
                "-i",
                device.source,
                *vf,
                "-f",
                "mjpeg",
                "-q:v",
                str(device.quality),
                "-",
            ]
        else:
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-rtsp_transport",
                "tcp",
                "-i",
                device.source,
                *vf,
                "-f",
                "mjpeg",
                "-q:v",
                str(device.quality),
                "-",
            ]
        kept_h = raw_h - device.trim_bottom_px
        out_w, out_h = (kept_h, raw_w) if device.rotate_deg in (90, 270) else (raw_w, kept_h)
        return FFmpegCamera(device.source, out_w, out_h, device.fps, clock, cmd)
    raise StartupError(
        f"camera driver {device.driver!r} is not yet available in this environment "
        "(supported ffmpeg drivers: 'avfoundation', 'v4l2', 'rtsp')"
    )


class UndistortCamera:
    """Wraps any `CameraSource` to undistort Brown-Conrady lens distortion into ideal pinhole images.

    Uses OpenCV `cv2.remap` when `cv2` is installed, otherwise falls back to a precomputed pure-NumPy
    bilinear remap (zero extra PyPI dependency).
    """

    def __init__(
        self,
        inner: CameraSource,
        focal_px: Sequence[float],
        principal_px: Sequence[float],
        distortion: Sequence[float],
    ) -> None:
        import numpy as np

        self._inner = inner
        self.device = inner.device
        self.width = int(inner.width)
        self.height = int(inner.height)
        fx, fy = float(focal_px[0]), float(focal_px[1])
        cx, cy = float(principal_px[0]), float(principal_px[1])
        coeffs = [float(c) for c in distortion]
        k1 = coeffs[0] if len(coeffs) > 0 else 0.0
        k2 = coeffs[1] if len(coeffs) > 1 else 0.0
        p1 = coeffs[2] if len(coeffs) > 2 else 0.0
        p2 = coeffs[3] if len(coeffs) > 3 else 0.0
        k3 = coeffs[4] if len(coeffs) > 4 else 0.0

        self._cv2: Any = None
        self._map_x: Any = None
        self._map_y: Any = None
        self.focal_px: list[float] = [fx, fy]
        self.principal_px: list[float] = [cx, cy]

        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError:
            cv2 = None

        if cv2 is not None:
            k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            dist_arr = np.array(coeffs, dtype=np.float64)
            new_k, _ = cv2.getOptimalNewCameraMatrix(k_mat, dist_arr, (self.width, self.height), 0.0)
            self._map_x, self._map_y = cv2.initUndistortRectifyMap(
                k_mat, dist_arr, None, new_k, (self.width, self.height), cv2.CV_32FC1
            )
            self._cv2 = cv2
            self.focal_px = [float(new_k[0, 0]), float(new_k[1, 1])]
            self.principal_px = [float(new_k[0, 2]), float(new_k[1, 2])]
        else:
            # Precompute exact Brown-Conrady inverse pixel map (dest ideal pinhole -> source distorted pixel).
            us = np.arange(self.width, dtype=np.float32)
            vs = np.arange(self.height, dtype=np.float32)
            uu, vv = np.meshgrid(us, vs)
            x = (uu - cx) / fx
            y = (vv - cy) / fy
            r2 = x * x + y * y
            radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            self._map_x = (xd * fx + cx).astype(np.float32)
            self._map_y = (yd * fy + cy).astype(np.float32)

    def latest(self, timeout_s: float = 3.0) -> tuple[bytes, float]:
        import numpy as np
        from PIL import Image

        jpeg, ts = self._inner.latest(timeout_s=timeout_s)
        arr = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
        if self._cv2 is not None:
            remapped = self._cv2.remap(arr, self._map_x, self._map_y, self._cv2.INTER_LINEAR)
        else:
            h, w, _ = arr.shape
            mx = self._map_x
            my = self._map_y
            valid = (mx >= 0.0) & (mx <= w - 1.001) & (my >= 0.0) & (my <= h - 1.001)
            x0 = np.clip(np.floor(mx).astype(np.int32), 0, w - 2)
            y0 = np.clip(np.floor(my).astype(np.int32), 0, h - 2)
            wx = np.clip(mx - x0, 0.0, 1.0)[..., None]
            wy = np.clip(my - y0, 0.0, 1.0)[..., None]
            top = arr[y0, x0] * (1.0 - wx) + arr[y0, x0 + 1] * wx
            bot = arr[y0 + 1, x0] * (1.0 - wx) + arr[y0 + 1, x0 + 1] * wx
            out = np.clip(top * (1.0 - wy) + bot * wy, 0.0, 255.0).astype(np.uint8)
            remapped = np.where(valid[..., None], out, 0)
        buf = io.BytesIO()
        Image.fromarray(remapped, mode="RGB").save(buf, format="JPEG", quality=90)
        return buf.getvalue(), ts


@dataclass(frozen=True)
class _BoundCamera:
    name: str
    role: Literal["robot", "spectator"]
    source: CameraSource
    resolved: ResolvedCamera | None  # None when legacy uncalibrated camera has no CameraRig/calibration entry
    focal_px: list[float] | None
    principal_px: list[float] | None


class CameraSet:
    """Unified multi-camera registry for any physical hardware backend (`lite6_real`, `so101_real`, custom).

    Consumes the exact same portable `CameraRig` layers as `MujocoBackend` (supporting merge/override,
    `enabled = false`, and `replace = true`), opens hardware devices lazily under one `ExitStack`, applies
    undistortion when `distortion` coefficients are present, and produces uniform `SensorInfo`, `FrameTransform`,
    and `CameraImage` observations.
    """

    def __init__(
        self,
        *,
        camera_layers: Sequence[CameraRig],
        clock: Clock,
        clock_id: str,
        world_id: str,
        started_host: float,
        injected_sources: Mapping[str, CameraSource] = (),
        allowed_parent_frames: set[str] | None = None,
        video_fps: float = 15.0,
    ) -> None:
        self._clock_id = clock_id
        self._world_id = world_id
        self._started_host = started_host
        self._video_fps = video_fps
        self._stack = contextlib.ExitStack()
        self._cameras: dict[str, _BoundCamera] = {}

        merged = CameraRig(version=1, replace=False, cameras={})
        for layer in camera_layers:
            merged = merge_camera_rigs(merged, layer)

        # Validate parent frames for all enabled cameras in the merged rig up front.
        resolved_map: dict[str, ResolvedCamera] = {}
        for name, spec in merged.cameras.items():
            if not spec.enabled:
                continue
            try:
                resolved = resolve_camera(name, spec)
            except ValueError as error:
                raise StartupError(f"camera {name!r}: {error}") from None
            if allowed_parent_frames is not None and resolved.parent_frame not in allowed_parent_frames:
                allowed = ", ".join(sorted(allowed_parent_frames))
                raise StartupError(
                    f"camera {name!r} is mounted on {resolved.parent_frame!r}; allowed frames here: {allowed}"
                )
            resolved_map[name] = resolved

        try:
            # 1. Bind every configured camera that has either an injected source or a [device] specification.
            for name, resolved in resolved_map.items():
                src: CameraSource | None = injected_sources.get(name)
                if src is None and resolved.device is not None:
                    src = self._stack.enter_context(
                        open_camera_device(
                            resolved.device,
                            (resolved.intrinsics.width, resolved.intrinsics.height),
                            clock,
                        )
                    )
                if src is None:
                    continue
                focal = list(resolved.intrinsics.focal_px)
                principal = list(resolved.intrinsics.principal_px)
                if resolved.distortion:
                    undist = UndistortCamera(src, focal, principal, resolved.distortion)
                    src = undist
                    focal = list(undist.focal_px)
                    principal = list(undist.principal_px)
                self._cameras[name] = _BoundCamera(
                    name=name,
                    role=resolved.role,
                    source=src,
                    resolved=resolved,
                    focal_px=focal,
                    principal_px=principal,
                )

            # 2. Keep any legacy/injected camera not explicitly disabled by a `replace=true` / `enabled=false` layer.
            disabled_names = {
                cname for layer in camera_layers for cname, cspec in layer.cameras.items() if not cspec.enabled
            }
            for name, src in injected_sources.items():
                if name in self._cameras or name in disabled_names or merged.replace:
                    continue
                self._cameras[name] = _BoundCamera(
                    name=name,
                    role="robot",
                    source=src,
                    resolved=None,
                    focal_px=None,
                    principal_px=None,
                )
        except BaseException:
            self._stack.close()
            raise

        self._resolved_all = resolved_map

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()

    @property
    def names(self) -> list[str]:
        return list(self._cameras)

    def camera_frames(self) -> list[str]:
        """Robot cameras with a valid pose (usable as `--frame <camera>` targets)."""
        return [
            cam.name
            for cam in self._cameras.values()
            if cam.role == "robot" and cam.resolved is not None and cam.resolved.calibration != "uncalibrated"
        ]

    def camera_calibrations(self) -> dict[str, CameraCalibration]:
        """Convert posed cameras into `CameraCalibration` map for `ModelKinematics(camera_overrides=...)`."""
        out: dict[str, CameraCalibration] = {}
        for cam in self._cameras.values():
            res = cam.resolved
            if res is None or res.calibration == "uncalibrated":
                continue
            out[cam.name] = CameraCalibration(
                parent_frame=res.parent_frame,
                focal_px=cam.focal_px or res.intrinsics.focal_px,
                principal_px=cam.principal_px or res.intrinsics.principal_px,
                position_m=list(res.position_m),
                orientation_xyzw=list(res.orientation_xyzw),
                reprojection_error_px=res.reprojection_error_px,
            )
        return out

    def transforms(self) -> list[FrameTransform]:
        """Static parent -> camera edges for every posed camera in this set."""
        out: list[FrameTransform] = []
        for cam in self._cameras.values():
            res = cam.resolved
            if res is None or res.calibration == "uncalibrated":
                continue
            out.append(
                FrameTransform(
                    parent=res.parent_frame,
                    child=cam.name,
                    position_m=list(res.position_m),
                    orientation_xyzw=list(res.orientation_xyzw),
                    calibration=res.calibration,
                )
            )
        return out

    def sensor_infos(self) -> list[SensorInfo]:
        """Build `SensorInfo` entries for every active camera in this set."""
        infos: list[SensorInfo] = []
        for cam in self._cameras.values():
            cal_state = cam.resolved.calibration if cam.resolved is not None else "uncalibrated"
            kind: Literal["camera", "spectator_camera"] = "camera" if cam.role == "robot" else "spectator_camera"
            infos.append(
                SensorInfo(
                    id=cam.name,
                    kind=kind,
                    provenance="sensed",
                    description=(
                        f"{cam.source.width}x{cam.source.height} RGB as JPEG from device {cam.source.device!r} "
                        f"({cal_state})"
                    ),
                    video_fps=self._video_fps,
                )
            )
        return infos

    def capture(self, sensor: str, transforms: Sequence[FrameTransform]) -> list[Frame]:
        """Capture one undistorted JPEG frame with canonical optical `CameraImage` metadata."""
        cam = self._cameras.get(sensor)
        if cam is None:
            raise RobotError("unsupported_sensor", f"no camera named {sensor!r}")
        jpeg, captured_host = cam.source.latest()
        capture_s = max(0.0, captured_host - self._started_host)
        common: dict[str, Any] = {
            "kind": "rgb",
            "media_type": "image/jpeg",
            "width": cam.source.width,
            "height": cam.source.height,
            "clock_id": self._clock_id,
            "clock_epoch": self._world_id,
            "capture_time_ns": str(round(capture_s * 1e9)),
        }
        res = cam.resolved
        if res is None or res.calibration == "uncalibrated" or cam.focal_px is None or cam.principal_px is None:
            return [Frame(image=CameraImage(**common, calibration="uncalibrated"), data=jpeg)]
        if res.parent_frame == "world":
            cam_pose = Pose(
                frame_id="world",
                position_m=list(res.position_m),
                orientation_xyzw=list(res.orientation_xyzw),
            )
        else:
            cam_pose, _ = resolve_transform(transforms, sensor, "world")
        image = CameraImage(
            **common,
            calibration=res.calibration,
            focal_px=list(cam.focal_px),
            principal_px=list(cam.principal_px),
            camera_pose=cam_pose,
        )
        return [Frame(image=image, data=jpeg)]
