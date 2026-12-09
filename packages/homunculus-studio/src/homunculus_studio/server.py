"""FastAPI server for `homunculus-studio` (REST + NDJSON execution stream + adaptive Three.js UI).

Owns one invariant:
  - Enforces single-flight execution via `asyncio.Lock` (returning 409 when busy), translates
    `RobotError` / `KeyError` / `ValueError` at the HTTP boundary, and streams live 25 Hz
    3D binary frames without blocking the asyncio event loop.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from homunculus.models import Action, RobotError

from .cli_export import action_to_cli
from .session import StudioSession

WEB_DIR = Path(__file__).resolve().parent / "web"


class ResetRequest(BaseModel):
    session_id: str | None = None


class RestoreRequest(BaseModel):
    node_id: str


class LabelRequest(BaseModel):
    node_id: str
    label: str


class PreviewRequest(BaseModel):
    target: str | None = None
    position_m: list[float] | None = Field(default=None, min_length=3, max_length=3)
    orientation_xyzw: list[float] | None = Field(default=None, min_length=4, max_length=4)
    joint_positions: dict[str, float] | None = None
    check_point_m: list[float] | None = Field(default=None, min_length=3, max_length=3)


class ExecuteRequest(BaseModel):
    action: Action
    label: str = ""
    anchor: dict[str, Any] | None = None
    max_wall_s: float = Field(default=120.0, gt=0.0, le=600.0)


class ManageStepRequest(BaseModel):
    operation: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    label: str = ""


class FormatCliRequest(BaseModel):
    action: Action


class ObserveRequest(BaseModel):
    camera: str
    record_step: bool = False


class UnprojectRequest(BaseModel):
    camera: str
    u: float
    v: float
    plane_z: float | None = None


class ForkRequest(BaseModel):
    parent_node_id: str
    kind: str
    params: dict[str, Any] = Field(default_factory=dict)
    label: str = ""


class ExportRequest(BaseModel):
    target: Literal["oracle", "dataset"] = "oracle"
    leaf_node_id: str | None = None


class CameraSetRequest(BaseModel):
    name: str = Field(min_length=1)
    spec: dict[str, Any]


class CameraRemoveRequest(BaseModel):
    name: str = Field(min_length=1)


class VisibilityRequest(BaseModel):
    point_world_m: list[float] = Field(min_length=3, max_length=3)
    use_preview: bool = False


class CameraExportRequest(BaseModel):
    replace: bool = False
    path: str | None = None


class BodyPoseRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    body: str
    position_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]


class _RevalidatingStaticFiles(StaticFiles):
    """Serve the web UI with `Cache-Control: no-cache` so browsers revalidate (cheap 304s) instead of
    pairing a fresh index.html with a stale studio.js after Studio is upgraded."""

    def file_response(self, *args: Any, **kwargs: Any) -> Any:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(session: StudioSession) -> FastAPI:
    """Create the Studio FastAPI app wired to a caller-constructed `StudioSession`."""
    busy = asyncio.Lock()
    active_cancels: set[threading.Event] = set()

    @asynccontextmanager
    async def exclusive() -> AsyncIterator[None]:
        if busy.locked():
            raise HTTPException(status_code=409, detail="Studio is busy executing an action")
        async with busy:
            yield

    @contextmanager
    def registered_cancel(event: threading.Event) -> Iterator[None]:
        active_cancels.add(event)
        try:
            yield
        finally:
            active_cancels.discard(event)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        with session:
            yield

    app = FastAPI(title="homunculus Studio", lifespan=lifespan)

    @app.exception_handler(RobotError)
    async def handle_robot_error(_request: Request, exc: RobotError) -> JSONResponse:
        status = 409 if exc.code in ("stale_context", "resource_busy") else 400
        return JSONResponse(status_code=status, content={"detail": exc.message, "code": exc.code})

    @app.exception_handler(KeyError)
    async def handle_key_error(_request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc.args[0] if exc.args else exc)})

    @app.exception_handler(ValueError)
    async def handle_value_error(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/api/bootstrap")
    async def get_bootstrap() -> dict[str, Any]:
        return await asyncio.to_thread(session.bootstrap_payload)

    @app.get("/api/scene")
    async def get_scene() -> dict[str, Any]:
        pack = session.scene_pack
        if pack is None:
            raise HTTPException(status_code=404, detail="3D scene is unavailable for this target")
        return pack.scene_meta

    @app.get("/api/meshes.bin")
    async def get_meshes() -> FileResponse:
        pack = session.scene_pack
        if pack is None:
            raise HTTPException(status_code=404, detail="3D meshes are unavailable for this target")
        return FileResponse(pack.meshes_bin_path, media_type="application/octet-stream")

    @app.get("/api/textures/{filename}")
    async def get_texture(filename: str) -> FileResponse:
        pack = session.scene_pack
        if pack is None:
            raise HTTPException(status_code=404, detail="3D textures are unavailable for this target")
        safe = Path(filename).name
        target = pack.textures_dir / safe
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Unknown texture {safe!r}")
        media = "image/webp" if target.suffix == ".webp" else "image/png"
        return FileResponse(target, media_type=media)

    @app.post("/api/format-cli")
    def post_format_cli(req: FormatCliRequest) -> dict[str, Any]:
        cmd = action_to_cli(req.action, wait=True)
        return {"argv": cmd.argv, "stdin_json": cmd.stdin_json, "display": cmd.display()}

    @app.post("/api/preview")
    async def post_preview(req: PreviewRequest) -> dict[str, Any]:
        if busy.locked():
            raise HTTPException(status_code=409, detail="Studio is busy executing an action")
        return await asyncio.to_thread(
            session.preview_kinematics,
            target=req.target,
            position_m=req.position_m,
            orientation_xyzw=req.orientation_xyzw,
            joint_positions=req.joint_positions,
            check_point_m=req.check_point_m,
        )

    @app.post("/api/stop")
    async def post_stop() -> dict[str, bool]:
        for ev in active_cancels:
            ev.set()
        return {"signalled": bool(active_cancels)}

    @app.post("/api/execute")
    async def post_execute(req: ExecuteRequest, request: Request) -> StreamingResponse:
        if busy.locked():
            raise HTTPException(status_code=409, detail="Studio is busy executing an action")

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        cancel_ev = threading.Event()

        def emit(payload: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, json.dumps(payload, separators=(",", ":")) + "\n")

        def on_frame(sim_time_s: float, frame: bytes | None, obs: Any) -> None:
            emit({
                "type": "frame",
                "sim_time_s": round(float(sim_time_s), 4),
                "frame_b64": base64.b64encode(frame).decode("ascii") if frame is not None else None,
                "samples": {rid: s.values for rid, s in obs.samples.items()} if obs is not None else {},
            })

        async def stream() -> AsyncIterator[str]:
            async with exclusive():
                with registered_cancel(cancel_ev):

                    def run_worker() -> None:
                        try:
                            node, goal, frame = session.execute_action(
                                req.action,
                                label=req.label,
                                anchor=req.anchor,
                                max_wall_s=req.max_wall_s,
                                on_frame=on_frame,
                                cancel_event=cancel_ev,
                            )
                            emit({
                                "type": "done",
                                "node": node,
                                "goal": goal.model_dump(),
                                "frame_b64": base64.b64encode(frame).decode("ascii") if frame is not None else None,
                            })
                        except RobotError as err:
                            emit({"type": "error", "code": err.code, "detail": err.message})
                        except Exception as err:
                            emit({"type": "error", "code": "internal_error", "detail": str(err)})
                        finally:
                            loop.call_soon_threadsafe(queue.put_nowait, None)

                    worker_task = asyncio.create_task(asyncio.to_thread(run_worker))
                    try:
                        while True:
                            if await request.is_disconnected():
                                cancel_ev.set()
                            item = await queue.get()
                            if item is None:
                                break
                            yield item
                    finally:
                        cancel_ev.set()
                        await worker_task

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    @app.post("/api/manage")
    async def post_manage(req: ManageStepRequest) -> dict[str, Any]:
        async with exclusive():
            node, op = await asyncio.to_thread(
                session.execute_management_step,
                req.operation,
                req.parameters,
                label=req.label,
            )
            return {"node": node, "operation": op.model_dump()}

    @app.post("/api/session/reset")
    async def post_reset(req: ResetRequest) -> dict[str, Any]:
        async with exclusive():
            return await asyncio.to_thread(session.reset_session, req.session_id)

    @app.post("/api/restore")
    async def post_restore(req: RestoreRequest) -> dict[str, Any]:
        async with exclusive():
            return await asyncio.to_thread(session.restore_checkpoint, req.node_id)

    @app.post("/api/label")
    async def post_label(req: LabelRequest) -> dict[str, Any]:
        async with exclusive():
            return {"node": await asyncio.to_thread(session.relabel_node, req.node_id, req.label)}

    @app.post("/api/observe")
    async def post_observe(req: ObserveRequest) -> dict[str, Any]:
        async with exclusive():
            return await asyncio.to_thread(session.observe_camera, req.camera, record_step=req.record_step)

    @app.post("/api/unproject")
    async def post_unproject(req: UnprojectRequest) -> dict[str, Any]:
        return await asyncio.to_thread(session.unproject_pixel, req.camera, req.u, req.v, plane_z=req.plane_z)

    @app.post("/api/fork")
    async def post_fork(req: ForkRequest) -> dict[str, Any]:
        async with exclusive():
            return await asyncio.to_thread(session.fork_precarious, req.parent_node_id, req.kind, req.params, req.label)

    @app.post("/api/export")
    async def post_export(req: ExportRequest) -> dict[str, Any]:
        async with exclusive():
            return await asyncio.to_thread(session.export, req.target, req.leaf_node_id)

    @app.get("/api/cameras")
    async def get_cameras() -> dict[str, Any]:
        return await asyncio.to_thread(session.cameras_state)

    @app.post("/api/cameras/set")
    async def post_camera_set(req: CameraSetRequest) -> dict[str, Any]:
        async with exclusive():
            return await asyncio.to_thread(session.set_camera, req.name, req.spec)

    @app.post("/api/cameras/remove")
    async def post_camera_remove(req: CameraRemoveRequest) -> dict[str, Any]:
        async with exclusive():
            return await asyncio.to_thread(session.remove_camera, req.name)

    @app.post("/api/cameras/visibility")
    async def post_camera_visibility(req: VisibilityRequest) -> dict[str, Any]:
        if busy.locked():
            raise HTTPException(status_code=409, detail="Studio is busy executing an action")
        reports = await asyncio.to_thread(session.check_visibility, req.point_world_m, use_preview=req.use_preview)
        return {"reports": reports}

    @app.get("/api/arrange")
    async def get_arrange() -> dict[str, Any]:
        return await asyncio.to_thread(session.scene_bodies)

    @app.post("/api/arrange/set")
    async def post_arrange_set(req: BodyPoseRequest) -> dict[str, Any]:
        async with exclusive():
            return await asyncio.to_thread(session.set_body_pose, req.body, req.position_m, req.orientation_xyzw)

    @app.post("/api/arrange/save")
    async def post_arrange_save() -> dict[str, Any]:
        async with exclusive():
            return await asyncio.to_thread(session.save_arrangement)

    @app.post("/api/arrange/discard")
    async def post_arrange_discard() -> dict[str, bool]:
        async with exclusive():
            await asyncio.to_thread(session.reload)
            return {"reloaded": True}

    @app.post("/api/cameras/export")
    async def post_camera_export(req: CameraExportRequest) -> dict[str, Any]:
        async with exclusive():
            out = Path(req.path) if req.path else None
            return await asyncio.to_thread(session.export_cameras, replace=req.replace, out_path=out)

    app.mount("/", _RevalidatingStaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app
