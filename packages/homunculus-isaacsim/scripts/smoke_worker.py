"""First-contact check of the simulator worker, without the homunculus service.

It plays the backend's side of the wire (protocol.py): starts worker.py under the Python it is given, loads a
robot config, holds home, moves one arm joint, closes the gripper, resets, and closes. It prints what it measured
and exits 0 only if every check passed.

    python smoke_worker.py --sim stub
    python smoke_worker.py --sim isaac --python C:\\path\\to\\env_isaacsim\\Scripts\\python.exe [--gui]

It needs Python 3.11 or newer (tomllib) and the standard library only, so Isaac Sim's own Python can run it, and
it runs on Windows, where the homunculus service does not.
"""

import argparse
import contextlib
import importlib.util
import os
import secrets
import socket
import subprocess
import sys
import time
import tomllib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "src" / "homunculus_isaacsim"

_spec = importlib.util.spec_from_file_location("_smoke_protocol", PACKAGE / "protocol.py")
protocol = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(protocol)


def wire_config(path):
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    data.setdefault("physics_dt", 0.005)
    usd = data["usd"]
    if not usd.startswith("isaac:") and "://" not in usd:
        data["usd"] = str((path.parent / usd).expanduser().resolve())
    return data


def ask(channel, op, **fields):
    channel.send(dict(fields, op=op))
    answer = channel.receive()
    if not answer.get("ok"):
        raise RuntimeError(f"{op} failed: {answer.get('error')}")
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sim", choices=["isaac", "stub"], default="stub")
    parser.add_argument("--python", default=sys.executable, help="the Python that runs the worker")
    parser.add_argument("--robot", type=Path, default=PACKAGE / "robots" / "franka.toml")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--startup-timeout-s", type=float, default=900.0)
    args = parser.parse_args()

    config = wire_config(args.robot)
    token = secrets.token_hex(16)
    results = []

    def check(name, passed, detail):
        results.append(passed)
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)

    def _stop_worker(process):
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    with contextlib.ExitStack() as stack:
        listener = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(1.0)
        command = [args.python, str(PACKAGE / "worker.py"), "--sim", args.sim]
        command += ["--connect", f"127.0.0.1:{listener.getsockname()[1]}"]
        if args.gui:
            command.append("--gui")
        print("starting:", " ".join(command), flush=True)
        started = time.monotonic()
        process = subprocess.Popen(command, env={**os.environ, protocol.TOKEN_ENV: token}, stdin=subprocess.DEVNULL)
        stack.callback(_stop_worker, process)
        while True:
            if process.poll() is not None:
                print(f"the worker exited with code {process.returncode} before connecting")
                return 1
            if time.monotonic() - started > args.startup_timeout_s:
                process.kill()
                print("the worker did not connect in time")
                return 1
            with contextlib.suppress(TimeoutError):
                connection, _ = listener.accept()
                break
        listener.close()

        connection.settimeout(120.0)
        with protocol.Channel(connection) as channel:
            hello = channel.receive()
            print(f"hello after {time.monotonic() - started:.1f} s: {hello.get('sim')} {hello.get('versions')}")
            check("hello", hello.get("token") == token and hello.get("hello") == protocol.VERSION, "token and version")

            loaded = ask(channel, "load", config=config)
            dt = loaded["physics_dt"]
            joints = loaded["joints"]
            arm = len(config["arm"]["joints"])
            home = list(config["arm"]["home"]) + list(config.get("gripper", {}).get("home", []))
            print(f"loaded {len(joints)} joints, physics_dt={dt}")
            for joint in joints:
                limits = f"[{joint['lower']:+.4f}, {joint['upper']:+.4f}]"
                print(f"    {joint['name']:22s} {limits}  vmax {joint['max_velocity']:.4g}")
            check("joint count", len(joints) == len(home), f"{len(joints)} reported, {len(home)} configured")
            for part in ("arm", "gripper"):
                table = config.get(part, {})
                if "lower" in table:
                    offset = 0 if part == "arm" else arm
                    worst = max(
                        max(abs(joints[offset + i]["lower"] - low), abs(joints[offset + i]["upper"] - high))
                        for i, (low, high) in enumerate(zip(table["lower"], table["upper"], strict=True))
                    )
                    check(f"{part} limits match the config", worst < 0.01, f"largest difference {worst:.4f}")

            zeros = [0.0] * len(home)

            def run(targets, velocities=None):
                # The backend sends a velocity with every position, as a reference does; a hold is zero velocity.
                steps = [{"positions": t, "velocities": velocities or zeros} for t in targets]
                return ask(channel, "step", steps=steps)["state"]

            # 1. Hold home for 2 s.
            state = run([home] * round(2.0 / dt))
            drift = max(abs(p - h) for p, h in zip(state["positions"], home, strict=True))
            check("holds home for 2 s", drift < 0.02, f"largest error {drift:.5f}")
            check("time advances", abs(state["time_s"] - 2.0) < dt, f"time_s {state['time_s']:.3f}")

            # 2. Ramp the first arm joint by +0.5 rad over 2 s, then hold 1 s.
            steps = round(2.0 / dt)
            ramp = [[home[0] + 0.5 * (i + 1) / steps, *home[1:]] for i in range(steps)]
            target = ramp[-1]
            run(ramp, [0.5 / 2.0, *zeros[1:]])
            state = run([target] * round(1.0 / dt))
            error = abs(state["positions"][0] - target[0])
            others = max(abs(p - h) for p, h in zip(state["positions"][1:arm], home[1:arm], strict=True))
            check("joint 1 follows a 0.5 rad ramp", error < 0.02, f"final error {error:.5f}")
            check("other arm joints stay put", others < 0.02, f"largest error {others:.5f}")

            # 3. Close the gripper over 1 s, then hold 1 s.
            if len(home) > arm:
                steps = round(1.0 / dt)
                closing = [target[:arm] + [h * (1 - (i + 1) / steps) for h in home[arm:]] for i in range(steps)]
                run(closing, zeros[:arm] + [-h / 1.0 for h in home[arm:]])
                state = run([closing[-1]] * steps)
                width = sum(state["positions"][arm:])
                check("gripper closes", width < 0.005, f"width {width:.5f} m")

            # 4. Reset.
            state = ask(channel, "reset")["state"]
            state = run([home] * round(0.5 / dt))
            drift = max(abs(p - h) for p, h in zip(state["positions"], home, strict=True))
            detail = f"error {drift:.5f}, time_s {state['time_s']:.3f}"
            check("reset returns to home", drift < 0.02 and state["time_s"] < 1.0, detail)
            print(f"efforts at rest: {[round(e, 2) for e in state['efforts']]}")

            ask(channel, "close")
    print(f"worker exit code {process.returncode}; {sum(results)}/{len(results)} checks passed")
    return 0 if all(results) and process.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
