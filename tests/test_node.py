import asyncio

import httpx
import numpy as np
from fastapi.testclient import TestClient

from skyhush.demo import LossyTransport
from skyhush.detector import GateConfig, ModelCard, WindowScore
from skyhush.node import EventLog
from skyhush.service.app import create_app


def score(change: str | None, active: bool) -> WindowScore:
    return WindowScore(0, 1, 3.0, active, change)  # pyright: ignore[reportArgumentType]


def test_event_log_opens_updates_and_closes_one_detection() -> None:
    log = EventLog("alder")
    log.record(score(None, False), 0)
    log.record(score("opened", True), 1)
    for i in range(9):
        log.record(score(None, True), 2 + i / 2)
    log.record(score("closed", False), 9)
    assert [e.kind for e in log.outbox] == ["opened", "updated", "updated", "closed"]
    assert len({e.detection_id for e in log.outbox}) == 1
    assert len({e.event_id for e in log.outbox}) == 4


def test_lost_replies_cause_resends_that_the_service_ignores() -> None:
    """End to end over a link that loses half of the replies."""
    from skyhush.node import Node

    card = ModelCard("test", "synthetic audio only", True, GateConfig.at(1.0))
    app = create_app(card)

    async def run() -> None:
        transport = LossyTransport(httpx.ASGITransport(app=app), loss=0.5, seed=1)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            node = Node("alder", AlwaysDrone(), card.gate, client)  # pyright: ignore[reportArgumentType]
            for i in range(60):
                node.hear(np.zeros(8000, dtype=np.float32), 1000.0 + i / 2)
                await node.send()
            for _ in range(20):
                await node.send()
            assert not node.log.outbox

    asyncio.run(run())
    state = TestClient(app).get("/api/state").json()
    assert len(state["alerts"]) == 1
    assert state["duplicates_dropped"] > 0


def test_a_hanging_network_does_not_stop_the_listening() -> None:
    from skyhush.node import Node

    class Hangs(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(3600)
            raise AssertionError("unreachable")

    async def run() -> None:
        async with httpx.AsyncClient(transport=Hangs(), base_url="http://test") as client:
            node = Node("alder", AlwaysDrone(), GateConfig.at(1.0), client)  # pyright: ignore[reportArgumentType]
            sender = asyncio.create_task(node.keep_sending())
            for i in range(20):
                node.hear(np.zeros(8000, dtype=np.float32), 1000.0 + i / 2)
                await asyncio.sleep(0)
            sender.cancel()
            assert node.log.outbox[0].kind == "opened"
            assert node.log.outbox[-1].at > 1008

    asyncio.run(asyncio.wait_for(run(), timeout=30))


def test_a_node_without_audio_sends_no_heartbeat() -> None:
    from skyhush.node import Node

    paths: list[str] = []

    def reply(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(204)

    async def run() -> None:
        transport = httpx.MockTransport(reply)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            node = Node("alder", AlwaysDrone(), GateConfig.at(1.0), client)  # pyright: ignore[reportArgumentType]
            await node.send()
            node.hear(np.zeros(8000, dtype=np.float32), 1000.0)
            await node.send()
            await node.send()

    asyncio.run(run())
    assert paths == ["/api/heartbeats"]


class AlwaysDrone:
    def __call__(self, windows: np.ndarray) -> np.ndarray:
        return np.full(len(windows), 5.0, dtype=np.float32)


def test_demo_scenario_covers_every_station() -> None:
    from skyhush.demo import scenario
    from skyhush.service.app import STATIONS

    assert set(scenario()) == {s.id for s in STATIONS}
