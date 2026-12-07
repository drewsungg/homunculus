"""Shared deterministic clock, principals, and event-driven HTTP test server helpers."""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import uvicorn

from homunculus.absorb import activate_plugins
from homunculus.runtime import Principal
from homunculus.server import Service, create_app

activate_plugins()

CLIENT = Principal("client")
OPERATOR = Principal("operator", operator=True)


class ManualClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t


class _SignallingServer(uvicorn.Server):
    """uvicorn.Server subclass that sets a real Event once startup completes (no polling)."""

    def __init__(self, config: uvicorn.Config, started_event: threading.Event) -> None:
        super().__init__(config)
        self._started_event = started_event

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self._started_event.set()


@contextmanager
def serving(service: Service) -> Iterator[str]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        started = threading.Event()
        server = _SignallingServer(
            uvicorn.Config(create_app(service), log_level="error", access_log=False),
            started,
        )
        with service:
            thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
            thread.start()
            try:
                if not started.wait(timeout=10.0):
                    raise RuntimeError("test uvicorn server failed to start within 10 s")
                yield f"http://127.0.0.1:{port}"
            finally:
                server.should_exit = True
                thread.join(timeout=5.0)
