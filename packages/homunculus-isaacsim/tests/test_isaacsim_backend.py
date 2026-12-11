"""The Isaac Sim backend against its stub simulator: the backend, the wire, and the worker's loop, with no Isaac Sim.

None of this is evidence about Isaac Sim itself. isaac.py is only checked for the Python it must run under.
"""

from __future__ import annotations

import ast
import contextlib
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import CLIENT, OPERATOR, ManualClock
from homunculus_isaacsim import backend as isaacsim
from homunculus_isaacsim import protocol
from homunculus_isaacsim.backend import IsaacSimBackend, find, load_config, robots

from homunculus.journal import Journal
from homunculus.models import (
    BaseVelocityGoal,
    GoalSubmit,
    GripperWidthGoal,
    HandPostureGoal,
    JointTrajectoryGoal,
    ManagementRequest,
    RobotError,
    SessionOpen,
    ToolPoseDelta,
    ToolPoseGoal,
    TrajectoryPoint,
)
from homunculus.move import BaseMoveGoal
from homunculus.runtime import Runtime, StartupError

PACKAGE = Path(isaacsim.__file__).parent
FRANKA = find("franka")
FAKE_ISAACSIM = Path(__file__).parent / "fake_isaacsim"
STEP_S = 0.01


def _finish(runtime: Runtime, clock: ManualClock, goal_id: str, seconds: float) -> str:
    for _ in range(round(seconds / STEP_S)):
        clock.t += STEP_S
        runtime.tick()
        if runtime.goal(goal_id).state in ("succeeded", "failed", "cancelled"):
            break
    return runtime.goal(goal_id).state


def _drive(backend: IsaacSimBackend, clock: ManualClock, tmp_path: Path) -> None:
    """An arm goal, a gripper goal, and a world reset, through the runtime, as a client's requests would run."""
    with (
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Runtime("franka", backend, journal, boot_id="boot", clock=clock) as runtime,
    ):
        context = runtime.describe().context_id
        session = runtime.open_session(CLIENT, SessionOpen(request_id="s", context_id=context)).session_id
        home = runtime.observe().samples["arm"].values["positions"]
        assert home["panda_joint4"] == pytest.approx(-1.57079)

        point = TrajectoryPoint(time_s=1.5, positions=[0.5], velocities=[0.0])
        reach = JointTrajectoryGoal(
            profile="joints.trajectory/1", target="arm", joints=["panda_joint1"], points=[point]
        )
        goal = runtime.submit_goal(
            CLIENT, GoalSubmit(request_id="g1", session_id=session, context_id=context, action=reach)
        )
        assert _finish(runtime, clock, goal.goal_id, 4.0) == "succeeded"
        arm = runtime.observe().samples["arm"].values["positions"]
        assert arm["panda_joint1"] == pytest.approx(0.5, abs=0.02)
        assert arm["panda_joint4"] == pytest.approx(-1.57079)  # a joint the goal did not name holds

        close = GripperWidthGoal(profile="gripper.width/1", target="gripper", width_m=0.02)
        goal = runtime.submit_goal(
            CLIENT, GoalSubmit(request_id="g2", session_id=session, context_id=context, action=close)
        )
        assert _finish(runtime, clock, goal.goal_id, 4.0) == "succeeded"
        assert runtime.observe().samples["gripper"].values["width_m"] == pytest.approx(0.02, abs=0.003)

        reset = runtime.manage(OPERATOR, ManagementRequest(request_id="r", context_id=context, operation="world.reset"))
        for _ in range(20):
            clock.t += STEP_S
            runtime.tick()
        assert runtime.operation(reset.operation_id).state == "succeeded"
        after = runtime.observe().samples
        assert after["arm"].values["positions"] == pytest.approx(home)
        assert after["gripper"].values["width_m"] == pytest.approx(0.08)


def test_arm_and_gripper_goals_run_through_the_worker_and_a_reset_returns_home(tmp_path: Path) -> None:
    clock = ManualClock()
    with IsaacSimBackend(clock, FRANKA, sim="stub", clock_mode="stepped") as backend:
        facts = backend.describe()
        assert facts.info.kind == "isaacsim" and facts.info.physics == "none"
        assert [binding.profile for binding in facts.bindings] == ["joints.trajectory/1", "gripper.width/1"]
        _drive(backend, clock, tmp_path)


def _pythons() -> list[str]:
    """This Python, and each older one found here that Isaac Sim has shipped with and that has numpy."""
    found = [sys.executable]
    for name in ("python3.11", "python3.12"):
        path = shutil.which(name)
        if path and subprocess.run([path, "-c", "import numpy"], capture_output=True, check=False).returncode == 0:
            found.append(path)
    return found


@pytest.mark.parametrize("python", _pythons())
def test_the_isaac_side_drives_a_fake_isaacsim_module(
    python: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """isaac.py and the worker, started as they would be for Isaac Sim, against tests/fake_isaacsim.

    The fake has the real module's names and signatures and none of its behaviour, so this is evidence that
    isaac.py is consistent with the API it was written against. It is not evidence about Isaac Sim.
    """
    pytest.importorskip("numpy")
    monkeypatch.setenv("PYTHONPATH", str(FAKE_ISAACSIM))
    clock = ManualClock()
    with IsaacSimBackend(clock, FRANKA, python=python, clock_mode="stepped") as backend:
        facts = backend.describe()
        assert facts.info.physics == "simulated" and facts.info.versions == {"isaacsim": "unknown"}
        # Limits come from the simulator, in the config's joint order though the fake lists its joints in another.
        limits = facts.bindings[0].limits.joints
        assert [joint.name for joint in limits] == [f"panda_joint{n}" for n in range(1, 8)]
        assert (limits[3].min_position, limits[3].max_position) == pytest.approx((-3.0718, -0.0698))
        assert limits[0].max_velocity == 1.5  # the config's cap, below the model's own 2.175
        _drive(backend, clock, tmp_path)


def test_the_factory_serves_the_bundled_franka_and_reads_its_options() -> None:
    with contextlib.ExitStack() as stack:
        served = robots(sim="stub", smooth="true", clock_mode="stepped")
        for backend in served.values():
            stack.enter_context(backend)
        assert list(served) == ["franka"]
        profiles = [binding.profile for binding in served["franka"].describe().bindings]
        assert "joints.smooth/1" in profiles
    with pytest.raises(StartupError, match="gui"):
        robots(sim="stub", gui="maybe")
    with pytest.raises(StartupError, match="bundled: franka"):
        robots(robot="nonesuch", sim="stub")


def test_a_simulator_that_cannot_start_is_a_startup_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clock = ManualClock()
    monkeypatch.delenv(isaacsim.PYTHON_ENV, raising=False)
    with pytest.raises(StartupError, match=r"python\.sh"):
        IsaacSimBackend(clock, FRANKA)
    with pytest.raises(StartupError, match="cannot start"):
        IsaacSimBackend(clock, FRANKA, python=str(tmp_path / "no-such-python"))
    # This Python has no Isaac Sim, so the worker dies on its first import, before it connects.
    with pytest.raises(StartupError, match="exited with status"):
        IsaacSimBackend(clock, FRANKA, python=sys.executable)


def test_a_config_the_simulator_cannot_use_is_refused_with_the_reason(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text(
        'usd = "robot.usd"\nprim_path = "/World/robot"\n[arm]\njoints = ["a", "b"]\nhome = [0.0]\n',
        encoding="utf-8",
    )
    with pytest.raises(StartupError, match="one position per joint"):
        load_config(bad)
    # A relative asset is beside the config, wherever the worker runs.
    good = tmp_path / "good.toml"
    good.write_text(
        'usd = "robot.usd"\nprim_path = "/World/robot"\n[arm]\njoints = ["a"]\nhome = [0.0]\n',
        encoding="utf-8",
    )
    assert load_config(good).wire["usd"] == str((tmp_path / "robot.usd").resolve())
    # The stub reads no model, so it needs the ranges the config left out; the worker's reason reaches the person.
    with pytest.raises(StartupError, match="lower"):
        IsaacSimBackend(ManualClock(), good, sim="stub")


@pytest.mark.parametrize("name", ["worker.py", "protocol.py", "stub.py", "isaac.py"])
def test_the_workers_files_parse_as_the_python_isaac_sim_brings(name: str) -> None:
    ast.parse((PACKAGE / name).read_text(encoding="utf-8"), feature_version=(3, 10))


HUMANOID = """
usd = "robot.usd"
prim_path = "/World/robot"
pose = [1.0, 2.0, 0.8, 90.0]

[base]
link = "pelvis"

[arms.left]
joints = ["l_shoulder", "l_elbow"]
home = [0.0, 0.5]
lower = [-2.0, -1.0]
upper = [2.0, 2.0]

[hands.left]
joints = ["l_thumb", "l_index"]
home = [0.0, 0.0]
lower = [0.0, -1.6]
upper = [1.6, 0.0]

[hands.left.postures]
open = [0.0, 0.0]
fist = [1.2, -1.4]

[cameras.head]
parent_frame = "torso"
pos_m = [0.1, 0.0, 0.4]
look_at_m = [1.0, 0.0, 0.0]
resolution = [32, 24]
depth = true
"""


def test_a_base_arms_hands_and_a_camera_are_served_from_one_config(tmp_path: Path) -> None:
    """A humanoid's config against the stub: a timed base goal, a hand posture, an arm goal, and a picture."""
    config = tmp_path / "humanoid.toml"
    config.write_text(HUMANOID, encoding="utf-8")
    clock = ManualClock()
    with (
        IsaacSimBackend(clock, config, sim="stub", clock_mode="stepped") as backend,
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Runtime("humanoid", backend, journal, boot_id="boot", clock=clock) as runtime,
    ):
        facts = backend.describe()
        assert [spec.id for spec in facts.resources] == ["left_arm", "left_hand", "base"]
        assert [(binding.profile, binding.target) for binding in facts.bindings] == [
            ("joints.trajectory/1", "left_arm"),
            ("hand.posture/1", "left_hand"),
            ("base.planar_velocity/1", "base"),
        ]
        assert {sensor.id: sensor.kind for sensor in facts.sensors}["head"] == "camera"

        context = runtime.describe().context_id
        session = runtime.open_session(CLIENT, SessionOpen(request_id="s", context_id=context)).session_id
        start = runtime.observe().samples["base"].values["positions"]
        assert (start["x_m"], start["y_m"]) == (1.0, 2.0) and start["yaw_rad"] == pytest.approx(1.5708, abs=1e-4)

        def run(request_id: str, action: object) -> str:
            submit = GoalSubmit(request_id=request_id, session_id=session, context_id=context, action=action)
            return _finish(runtime, clock, runtime.submit_goal(CLIENT, submit).goal_id, 6.0)

        # Forward is along the heading: the robot faces +Y, so 0.3 m/s for 2 s moves it 0.6 m in y.
        forward = BaseVelocityGoal(
            profile="base.planar_velocity/1",
            target="base",
            forward_m_s=0.3,
            left_m_s=0.0,
            yaw_rate_rad_s=0.0,
            duration_s=2.0,
        )
        assert run("b", forward) == "succeeded"
        after = runtime.observe().samples["base"].values["positions"]
        assert after["x_m"] == pytest.approx(1.0, abs=0.01) and after["y_m"] == pytest.approx(2.6, abs=0.02)

        assert run("h", HandPostureGoal(profile="hand.posture/1", target="left_hand", posture="fist")) == "succeeded"
        hand = runtime.observe().samples["left_hand"].values["positions"]
        assert hand["l_thumb"] == pytest.approx(1.2, abs=0.05) and hand["l_index"] == pytest.approx(-1.4, abs=0.05)

        point = TrajectoryPoint(time_s=1.5, positions=[1.0], velocities=[0.0])
        bend = JointTrajectoryGoal(profile="joints.trajectory/1", target="left_arm", joints=["l_elbow"], points=[point])
        assert run("a", bend) == "succeeded"

        seen = runtime.observe(cameras=["head"])
        # A camera with depth gives two pictures: colour, and float32 metres as a .npy, pixel for pixel.
        assert [(i.sensor, i.kind, i.width, i.height) for i in seen.images] == [
            ("head", "rgb", 32, 24),
            ("head", "depth", 32, 24),
        ]
        media_type, data = runtime.image(seen.images[0].handle)
        assert media_type == "image/png" and data.startswith(b"\x89PNG")
        media_type, data = runtime.image(seen.images[1].handle)
        assert media_type == "application/x-npy" and data.startswith(b"\x93NUMPY")
        header = data[10 : 10 + int.from_bytes(data[8:10], "little")]
        assert b"'shape': (24, 32)" in header and len(data) == 10 + len(header) + 4 * 24 * 32
        assert (10 + len(header)) % 64 == 0


def test_a_config_names_what_it_is_missing(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('usd = "robot.usd"\nprim_path = "/World/robot"\n', encoding="utf-8")
    with pytest.raises(StartupError, match=r"\[arm\] table"):
        load_config(bad)
    bad.write_text('usd = "r.usd"\nprim_path = "/r"\n[hands.left]\njoints = ["a"]\nhome = [0.0]\n', encoding="utf-8")
    with pytest.raises(StartupError, match="postures"):
        load_config(bad)
    bad.write_text(
        'usd = "r.usd"\nprim_path = "/r"\n[base]\nlink = "pelvis"\n[cameras.head]\nwidth = 8\n',
        encoding="utf-8",
    )
    with pytest.raises(StartupError, match="not a camera spec"):
        load_config(bad)
    # A scene is a file beside the config, like the asset.
    good = tmp_path / "good.toml"
    good.write_text(
        'usd = "isaac:/r.usd"\nprim_path = "/r"\nscene = "flat.usda"\n[base]\nlink = "pelvis"\n',
        encoding="utf-8",
    )
    assert load_config(good).wire["scene"] == str((tmp_path / "flat.usda").resolve())


def test_snapshot_and_restore_put_the_world_back(tmp_path: Path) -> None:
    """With authoring on: move the arm, take a snapshot, move it again, restore, and the arm is back."""
    clock = ManualClock()
    with (
        IsaacSimBackend(clock, FRANKA, sim="stub", clock_mode="stepped", authoring=True) as backend,
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Runtime("franka", backend, journal, boot_id="boot", clock=clock) as runtime,
    ):
        assert {"studio.snapshot", "studio.restore"} <= {op.name for op in backend.describe().management}
        context = runtime.describe().context_id
        session = runtime.open_session(CLIENT, SessionOpen(request_id="s", context_id=context)).session_id

        def move(request_id: str, to: float) -> None:
            point = TrajectoryPoint(time_s=1.5, positions=[to], velocities=[0.0])
            goal = JointTrajectoryGoal(
                profile="joints.trajectory/1", target="arm", joints=["panda_joint1"], points=[point]
            )
            submit = GoalSubmit(request_id=request_id, session_id=session, context_id=context, action=goal)
            assert _finish(runtime, clock, runtime.submit_goal(CLIENT, submit).goal_id, 4.0) == "succeeded"

        move("a", 0.5)
        kept = backend.manage("studio.snapshot", {})
        move("b", -0.4)
        back = backend.manage("studio.restore", {"snapshot_b64": kept["snapshot_b64"]})
        assert back["sim_time_s"] == pytest.approx(kept["sim_time_s"])
        clock.t += STEP_S
        runtime.tick()
        assert runtime.observe().samples["arm"].values["positions"]["panda_joint1"] == pytest.approx(0.5, abs=0.02)
        with pytest.raises(RobotError, match="cannot be read"):
            backend.manage("studio.restore", {"snapshot_b64": "bm90IGEgc25hcHNob3Q="})


def test_a_rig_is_served_with_its_tool_pose_and_cameras(tmp_path: Path) -> None:
    """The MuJoCo backend's Panda rig, by name: the same joints, a tool-pose goal solved on its MuJoCo model,
    and its wrist camera as a frame. The stub moves the joints; nothing here converts the model to USD."""
    pytest.importorskip("mujoco")
    clock = ManualClock()
    with (
        IsaacSimBackend(clock, find("panda"), sim="stub", clock_mode="stepped") as backend,
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Runtime("panda", backend, journal, boot_id="boot", clock=clock) as runtime,
    ):
        facts = backend.describe()
        assert [spec.id for spec in facts.resources] == ["arm", "gripper"]
        assert [binding.profile for binding in facts.bindings] == [
            "tool.pose.linear/1",
            "joints.trajectory/1",
            "gripper.width/1",
        ]
        assert "wrist" in facts.frames and {s.id: s.kind for s in facts.sensors}["wrist"] == "camera"
        exported = backend._config.exported
        assert exported is not None and (exported / "src" / "compiled.xml").is_file()

        context = runtime.describe().context_id
        session = runtime.open_session(CLIENT, SessionOpen(request_id="s", context_id=context)).session_id
        before = runtime.observe().samples["arm"].values["tool"]["position_m"]
        lift = ToolPoseGoal(
            profile="tool.pose.linear/1", target="arm", delta_pose=ToolPoseDelta(position_m=[0.0, 0.0, 0.08])
        )
        submit = GoalSubmit(request_id="g", session_id=session, context_id=context, action=lift)
        assert _finish(runtime, clock, runtime.submit_goal(CLIENT, submit).goal_id, 8.0) == "succeeded"
        after = runtime.observe().samples["arm"].values["tool"]["position_m"]
        assert after[2] - before[2] == pytest.approx(0.08, abs=0.015)
        assert after[0] == pytest.approx(before[0], abs=0.015) and after[1] == pytest.approx(before[1], abs=0.015)
    assert not exported.exists()  # the exported model goes when the backend closes


SCENE = """<mujoco model="task">
  <worldbody>
    <site name="robot_mount" pos="0.3 0.2 0"/>
    <geom name="floor" type="plane" size="3 3 0.1"/>
    <body name="block" pos="0.9 0.2 0.05">
      <freejoint/>
      <geom name="block" type="box" size="0.03 0.03 0.03" mass="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_a_rig_stands_in_a_task_scene_and_takes_cameras_while_it_runs(tmp_path: Path) -> None:
    """The MuJoCo backend's `scene` option: the rig's own props go, the scene comes in around the robot, which
    stands at the scene's mount site. And Studio's cameras: one added, served, and taken away again."""
    pytest.importorskip("mujoco")
    scene = tmp_path / "task.xml"
    scene.write_text(SCENE, encoding="utf-8")
    with pytest.raises(StartupError, match="are for a rig"):
        IsaacSimBackend(ManualClock(), FRANKA, sim="stub", clock_mode="stepped", scene=scene)
    clock = ManualClock()
    with IsaacSimBackend(
        clock, find("panda"), sim="stub", clock_mode="stepped", scene=scene, authoring=True
    ) as backend:
        exported = (backend._config.exported / "src" / "compiled.xml").read_text(encoding="utf-8")
        assert '<body name="env_block"' in exported and '<body name="mug' not in exported
        # The hand is where it was above the rig's own table, moved by the mount.
        backend.advance()
        there = backend.advance().samples["arm"].values["tool"]["position_m"]
        with IsaacSimBackend(ManualClock(), find("panda"), sim="stub", clock_mode="stepped") as plain:
            plain.advance()
            here = plain.advance().samples["arm"].values["tool"]["position_m"]
        assert [round(a - b, 3) for a, b in zip(there, here, strict=True)][:2] == [0.3, 0.2]

        spec = {"pos_m": [1.2, 0.0, 0.8], "look_at_m": [0.4, 0.0, 0.3], "resolution": [64, 48], "depth": True}
        made = backend.manage("studio.set_camera", {"name": "side", "spec": spec})
        assert (made["width"], made["height"], made["role"]) == (64, 48, "robot")
        assert "side" in backend.describe().frames
        assert [frame.image.kind for frame in backend.capture("side")] == ["rgb", "depth"]
        assert backend.manage("studio.remove_camera", {"name": "side"}) == {"removed": "side"}
        assert "side" not in backend.describe().frames
        with pytest.raises(RobotError, match="no camera named"):
            backend.capture("side")


def test_an_environment_file_extends_a_base_config(tmp_path: Path) -> None:
    """An environment file extends a robot config (bundled or local .toml), overlaying only what differs."""
    policy = tmp_path / "walk.pt"
    policy.write_bytes(b"stub-policy")
    base = tmp_path / "biped.toml"
    base.write_text(
        HUMANOID
        + "\n[base.walk]\n"
        + 'policy = "walk.pt"\n'
        + 'joints = ["l_hip", "r_hip"]\n'
        + "stance = [0.0, 0.0]\n"
        + "stiffness = [100.0, 100.0]\n"
        + "damping = [2.0, 2.0]\n",
        encoding="utf-8",
    )
    alone = load_config(base)
    assert [group.id for group in alone.groups] == ["left_arm", "left_hand"]
    assert alone.wire["base"]["walk"]["policy"] == str(policy.resolve()) and "scene" not in alone.wire

    glide = tmp_path / "biped_glide.toml"
    glide.write_text('extends = "biped.toml"\n[base]\nwalk = false\n', encoding="utf-8")
    assert "walk" not in load_config(glide).base  # a key set to false takes the table away

    room = tmp_path / "room.toml"
    room.write_text(
        'extends = "biped.toml"\nscene = "room.usda"\nground = false\npose = [2.0, 3.0, 0.8, 90.0]\n'
        '[base]\nmax_forward_m_s = 0.3\n[cameras.door]\nprim = "/World/Cameras/door"\nwidth = 64\nheight = 48\n',
        encoding="utf-8",
    )
    there = load_config(room)
    assert there.groups == alone.groups and there.sha256 != alone.sha256
    assert there.wire["scene"] == str((tmp_path / "room.usda").resolve())
    assert there.base["max_forward_m_s"] == 0.3 and there.base["walk"] == alone.base["walk"]
    assert sorted(there.cameras) == ["door", "head"]

    franka_room = tmp_path / "franka_room.toml"
    franka_room.write_text('extends = "franka"\nscene = "bench.usda"\n', encoding="utf-8")
    assert load_config(franka_room).wire["scene"] == str((tmp_path / "bench.usda").resolve())

    room.write_text('extends = "nobody"\n', encoding="utf-8")
    with pytest.raises(StartupError, match="not a bundled robot"):
        load_config(room)


def test_closed_loop_planar_move_runs_through_runtime(tmp_path: Path) -> None:
    """PR #8 parity: Runtime synthesizes closed-loop base.planar_move/1 over IsaacSimBackend's velocity stream."""
    config = tmp_path / "humanoid_move.toml"
    config.write_text(HUMANOID.replace('link = "pelvis"', 'link = "pelvis"\nbrake_lead_s = 0.25'), encoding="utf-8")
    clock = ManualClock()
    with (
        IsaacSimBackend(clock, config, sim="stub", clock_mode="stepped") as backend,
        Journal(tmp_path / "j.sqlite", "boot") as journal,
        Runtime("humanoid", backend, journal, boot_id="boot", clock=clock) as runtime,
    ):
        desc = runtime.describe()
        move_bindings = [b for b in desc.profiles if b.profile == "base.planar_move/1"]
        assert len(move_bindings) == 1
        assert move_bindings[0].limits.brake_lead_s == pytest.approx(0.25)

        session = runtime.open_session(CLIENT, SessionOpen(request_id="s", context_id=desc.context_id)).session_id
        goal = runtime.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="m1",
                session_id=session,
                context_id=desc.context_id,
                action=BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=0.5),
            ),
        )
        assert _finish(runtime, clock, goal.goal_id, 10.0) == "succeeded"
        pos = runtime.observe().samples["base"].values["positions"]
        # Starts at (1.0, 2.0) facing +Y (90 deg), so forward 0.5 m moves to y ~= 2.5.
        assert pos["x_m"] == pytest.approx(1.0, abs=0.05)
        assert pos["y_m"] == pytest.approx(2.5, abs=0.06)


def test_close_aborts_in_flight_slow_request_without_blocking() -> None:
    """close() must abort an in-flight 300 s request immediately instead of blocking on _wire or BufferedReader."""
    clock = ManualClock()
    backend = IsaacSimBackend(clock, FRANKA, sim="stub", clock_mode="stepped")
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.create_connection(("127.0.0.1", server.getsockname()[1]), timeout=5.0)
    peer, _ = server.accept()

    # Swap the backend's live channel for a silent peer so _request blocks in receive() with SLOW_REQUEST_TIMEOUT_S.
    real_channel = backend._channel
    assert real_channel is not None
    backend._channel = protocol.Channel(client)
    in_flight = threading.Event()
    errors: list[BaseException] = []

    def slow_capture() -> None:
        in_flight.set()
        try:
            backend._request({"op": "capture", "camera": "head"}, timeout_s=isaacsim.SLOW_REQUEST_TIMEOUT_S)
        except BaseException as exc:
            errors.append(exc)

    try:
        worker = threading.Thread(target=slow_capture)
        worker.start()
        in_flight.wait(timeout=2.0)
        # Wait until the request has been sent and slow_capture holds _wire inside receive().
        assert peer.recv(4096)

        t0 = time.monotonic()
        backend.close()
        elapsed = time.monotonic() - t0
        worker.join(timeout=2.0)

        assert not worker.is_alive()
        assert elapsed < 2.0
        assert errors and isinstance(errors[0], ConnectionError)
    finally:
        real_channel.close()
        with contextlib.suppress(OSError):
            peer.close()
        with contextlib.suppress(OSError):
            server.close()


def test_timeout_invalidates_channel_so_next_request_cannot_read_stale_reply() -> None:
    """A timed-out request must drop the channel so a late reply never shifts the next request's response."""
    clock = ManualClock()
    with IsaacSimBackend(clock, FRANKA, sim="stub", clock_mode="stepped") as backend:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        client = socket.create_connection(("127.0.0.1", server.getsockname()[1]), timeout=5.0)
        peer, _ = server.accept()
        real_channel = backend._channel
        backend._channel = protocol.Channel(client)
        try:
            with pytest.raises(ConnectionError):
                backend._request({"op": "capture", "camera": "head"}, timeout_s=0.05)
            # Even if the peer writes a late reply now, the channel is closed and cannot be reused.
            with contextlib.suppress(OSError):
                peer.sendall(b'{"ok":true,"stale":true}\n')
            with pytest.raises(ConnectionError, match="not running"):
                backend._request({"op": "reset"}, timeout_s=0.1)
        finally:
            backend._channel = real_channel
            with contextlib.suppress(OSError):
                peer.close()
            with contextlib.suppress(OSError):
                server.close()


def test_advance_skips_stepping_during_async_reset_and_rejects_duplicate_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While an async world.reset runs, advance() must not send step requests and duplicate resets are rejected."""
    clock = ManualClock()
    with IsaacSimBackend(clock, FRANKA, sim="stub", clock_mode="realtime") as backend:
        gate = threading.Event()
        entered = threading.Event()
        ops: list[str] = []
        original_request = backend._request

        def intercepted(message: dict[str, object], timeout_s: float = isaacsim.REQUEST_TIMEOUT_S) -> dict[str, object]:
            ops.append(str(message.get("op")))
            if message.get("op") == "reset":
                entered.set()
                gate.wait(timeout=5.0)
            return original_request(message, timeout_s=timeout_s)

        monkeypatch.setattr(backend, "_request", intercepted)
        backend._behind = 0.05  # queued time from before the reset started
        future = backend.manage("world.reset", {})
        assert entered.wait(timeout=2.0)

        with pytest.raises(RobotError, match="already in progress"):
            backend.manage("world.reset", {})

        feedback = backend.advance()
        assert "step" not in ops
        assert all(feedback.stopped.values())

        gate.set()
        for _ in range(50):
            backend.advance()
            if future.done():
                break
            time.sleep(0.01)
        assert future.done() and "world_id" in future.result(timeout=1.0)
