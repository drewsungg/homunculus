"""CLI entry point for `homunculus studio` and `homunculus-studio`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

from homunculus.runtime import StartupError

from .server import create_app
from .session import LocalLaunch, RemoteAttach, StudioSession


def _parse_backend_arg(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    return key, value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="homunculus studio",
        description="Interactive 3D point-space Oracle Studio for any homunculus embodiment and environment.",
    )
    parser.add_argument(
        "rig",
        nargs="?",
        metavar="RIG",
        help="built-in or absorbed rig name (panda, ur5e, so101, lite6) or path to a rig folder (default: panda)",
    )
    parser.add_argument("--scene", type=Path, metavar="XML", help="task MJCF scene file to compose around RIG")
    parser.add_argument(
        "--cameras",
        type=Path,
        metavar="TOML",
        help="portable cameras.toml / .json camera rig to merge/override (or replace) cameras",
    )
    parser.add_argument("--mount", metavar="SITE", help="mount site name inside --scene (default: robot_mount)")
    parser.add_argument(
        "--mount-pos",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="override robot mount position in metres",
    )
    parser.add_argument(
        "--mount-quat",
        nargs=4,
        type=float,
        metavar=("W", "X", "Y", "Z"),
        help="override robot mount quaternion (w x y z)",
    )
    parser.add_argument(
        "--backend",
        metavar="SPEC",
        help="custom homunculus backend name, entry point, MODULE:FUNCTION, or path/to/file.py:FUNCTION",
    )
    parser.add_argument(
        "--backend-arg",
        type=_parse_backend_arg,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="option passed to --backend (repeatable)",
    )
    parser.add_argument("--hooks", metavar="SPEC", help="optional TaskHooks (MODULE:Class or path/to/hooks.py:Class)")
    parser.add_argument("--robot-id", metavar="ID", help="robot ID override")
    parser.add_argument(
        "--clock-mode",
        choices=("stepped", "realtime"),
        default="stepped",
        help="physics clock mode for local MuJoCo hosting (default: stepped)",
    )
    parser.add_argument(
        "--target",
        metavar="NAME_OR_URL",
        help="attach to an already-running homunculus target name or http:// URL instead of hosting locally",
    )
    parser.add_argument("--token", metavar="TOKEN", help="client token when --target is an http:// URL")
    parser.add_argument("--operator-token", metavar="TOKEN", help="operator token when --target is an http:// URL")
    parser.add_argument("--session-id", metavar="ID", help="explicit session directory name")
    parser.add_argument("--studio-dir", type=Path, metavar="DIR", help="directory for Studio cache and sessions")
    parser.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8790, help="bind port (default: 8790)")
    parser.add_argument(
        "--log-level",
        default="warning",
        choices=("debug", "info", "warning", "error"),
        help="uvicorn log level (default: warning)",
    )
    return parser


def run(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.target is not None:
        if args.rig or args.scene or args.backend:
            raise StartupError("cannot combine --target with RIG, --scene, or --backend")
        is_url = args.target.startswith(("http://", "https://"))
        launch: LocalLaunch | RemoteAttach = RemoteAttach(
            target=None if is_url else args.target,
            url=args.target if is_url else None,
            robot_id=args.robot_id,
            token=args.token,
            operator_token=args.operator_token,
        )
    else:
        launch = LocalLaunch(
            rig=args.rig,
            scene=args.scene.expanduser().resolve() if args.scene else None,
            cameras=args.cameras.expanduser().resolve() if args.cameras else None,
            mount=args.mount,
            mount_pos=args.mount_pos,
            mount_quat=args.mount_quat,
            backend=args.backend,
            backend_args=dict(args.backend_arg),
            robot_id=args.robot_id,
            clock_mode=args.clock_mode,
            hooks_spec=args.hooks,
        )

    session = StudioSession(launch, studio_root=args.studio_dir, session_id=args.session_id)
    app = create_app(session)
    print(f"homunculus studio listening on http://{args.host}:{args.port}/", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def main() -> int:
    return run(sys.argv[1:])
