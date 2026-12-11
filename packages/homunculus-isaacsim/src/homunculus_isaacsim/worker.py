"""The simulator's side of the wire (protocol.py). The backend starts this file; nobody else needs to.

    <python> worker.py --sim isaac|stub --connect 127.0.0.1:PORT [--gui]

For `--sim isaac`, <python> is Isaac Sim's own (its python.sh, or the Python of an environment with the
`isaacsim` pip package). That Python is older than the one homunculus needs, so this file is run by its path,
imports nothing from homunculus, and uses nothing newer than Python 3.10. Its neighbours are loaded by path too,
so that nothing from the backend's environment ends up on the simulator's sys.path.

Isaac Sim writes its log to stdout, which is why the wire is a socket and not this process's pipes.
"""

import argparse
import importlib.util
import os
import socket
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _neighbour(name):
    spec = importlib.util.spec_from_file_location("_homunculus_isaacsim_" + name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _handle(sim, request):
    op = request.get("op")
    if op == "load":
        facts = sim.load(request["config"])
        return dict(facts, state=sim.state())
    if op == "step":
        states = []
        for step in request["steps"]:
            if "base" in step:
                sim.command(step["positions"], step["velocities"], step["base"])
            else:
                sim.command(step["positions"], step["velocities"])
            sim.step()
            states.append(sim.state())
        return {"states": states, "state": states[-1] if states else sim.state()}
    if op == "reset":
        sim.reset()
        return {"state": sim.state()}
    if op == "capture":
        return sim.capture(request["camera"])
    if op == "camera":
        sim.set_camera(request["name"], request.get("camera"))
        return {}
    if op == "snapshot":
        return {"snapshot": sim.snapshot(), "state": sim.state()}
    if op == "restore":
        sim.restore(request["snapshot"])
        return {"state": sim.state()}
    if op == "perturb":
        sim.perturb(request["kind"], request.get("params") or {})
        return {"state": sim.state()}
    raise ValueError(f"unknown op {op!r}")


def _connect(host, port, attempts=5):
    """Connect to the backend. A Windows simulator reaching a service in WSL goes through WSL's localhost
    forwarding, which now and then refuses the first try."""
    for attempt in range(1, attempts):
        try:
            return socket.create_connection((host, port), timeout=30)
        except OSError as error:
            print(f"worker: cannot reach the backend at {host}:{port} ({error}); try {attempt} of {attempts}")
            time.sleep(2.0)
    return socket.create_connection((host, port), timeout=30)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sim", choices=["isaac", "stub"], required=True)
    parser.add_argument("--connect", required=True, metavar="HOST:PORT")
    parser.add_argument("--gui", action="store_true", help="open the simulator's window instead of running headless")
    args = parser.parse_args(argv)
    if sys.path and Path(sys.path[0]).resolve() == HERE:
        del sys.path[0]  # run by path: keep this folder's file names from shadowing the simulator's modules
    protocol = _neighbour("protocol")
    token = os.environ.get(protocol.TOKEN_ENV, "")

    # The simulator starts first: it can take minutes, and the backend waits for the hello that follows.
    sim_cls = _neighbour("isaac").IsaacSim if args.sim == "isaac" else _neighbour("stub").StubSim
    host, _, port = args.connect.rpartition(":")
    with sim_cls(headless=not args.gui) as sim, protocol.Channel(_connect(host, int(port))) as channel:
        channel.settimeout(None)
        channel.send({"hello": protocol.VERSION, "token": token, "sim": sim.name, "versions": sim.versions})
        while True:
            try:
                request = channel.receive()
            except protocol.Closed:
                return 0  # the backend is gone
            if request.get("op") == "close":
                channel.send({"ok": True})
                return 0
            try:
                answer = dict(_handle(sim, request), ok=True)
            except Exception as error:  # reported to the backend, which decides what it means
                traceback.print_exc()
                answer = {"ok": False, "error": f"{type(error).__name__}: {error}"}
            channel.send(answer)


if __name__ == "__main__":
    sys.exit(main())
