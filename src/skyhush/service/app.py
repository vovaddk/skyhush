"""HTTP layer: ingest, live stream, acknowledgement and the built dashboard."""

# pyright: reportUnusedFunction=false
# (route handlers are used through their decorators)

import asyncio
import secrets
import time
from collections.abc import AsyncIterable, Callable
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.staticfiles import StaticFiles

from skyhush.detector import ModelCard, sigmoid
from skyhush.service.book import AlertBook, UnknownAlert, UnknownStation
from skyhush.service.schema import EventBatch, Heartbeat, IngestResult, Snapshot, Station

STREAM_INTERVAL_S = 0.5

# Invented posts on an invented grid, named after trees.
STATIONS = [
    Station(id="alder", name="Alder", x_m=0, y_m=600),
    Station(id="birch", name="Birch", x_m=1500, y_m=0),
    Station(id="cedar", name="Cedar", x_m=3100, y_m=700),
    Station(id="dogwood", name="Dogwood", x_m=900, y_m=2300),
    Station(id="elder", name="Elder", x_m=2600, y_m=2700),
    Station(id="fir", name="Fir", x_m=4600, y_m=1900),
]


def parse_node_tokens(text: str, stations: list[Station] | None = None) -> dict[str, str]:
    """Read "alder=token,birch=token". Refuses gaps, repeats and unknown stations."""
    known = {s.id for s in stations or STATIONS}
    tokens: dict[str, str] = {}
    for entry in text.split(","):
        station, _, token = (part.strip() for part in entry.partition("="))
        if station not in known or station in tokens or not token or token in tokens.values():
            raise ValueError(f"needs one distinct token per known station, problem at {station!r}")
        tokens[station] = token
    return tokens


def create_app(
    card: ModelCard,
    *,
    stations: list[Station] | None = None,
    node_tokens: dict[str, str] | None = None,
    dashboard: Path | None = None,
    clock: Callable[[], float] = time.time,
) -> FastAPI:
    app = FastAPI(title="skyhush alert service", version="0.1.0")
    book = AlertBook(stations or STATIONS)
    app.state.book = book

    def sender(x_node_token: Annotated[str | None, Header()] = None) -> str | None:
        """The station that owns the presented token, or None if tokens are not in use."""
        if node_tokens is None:
            return None
        given = (x_node_token or "").encode()
        owner = None
        for station, token in node_tokens.items():
            if secrets.compare_digest(given, token.encode()):
                owner = station
        if owner is None:
            raise HTTPException(401, "missing or wrong X-Node-Token")
        return owner

    def require_own(sent_by: str | None, *node_ids: str) -> None:
        if sent_by is not None and any(node_id != sent_by for node_id in node_ids):
            raise HTTPException(403, "a station can only report for itself")

    def from_dashboard(x_requested_with: Annotated[str | None, Header()] = None) -> None:
        """Another website cannot add this header, because the service allows no other origin."""
        if x_requested_with != "skyhush":
            raise HTTPException(403, "missing X-Requested-With: skyhush")

    def snapshot() -> Snapshot:
        now = clock()
        book.tick(now)
        return Snapshot(
            now=now,
            trace_step_s=book.config.trace_step_s,
            model=card.name,
            synthetic=card.synthetic,
            enter_probability=sigmoid(card.gate.enter),
            nodes=book.nodes(now),
            alerts=book.alerts(),
            duplicates_dropped=book.duplicates_dropped,
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/events")
    async def events(
        batch: EventBatch, sent_by: Annotated[str | None, Depends(sender)]
    ) -> IngestResult:
        require_own(sent_by, *(event.node_id for event in batch.events))
        now = clock()
        try:
            book.check_stations(batch.events)  # all or nothing, so a node can resend the batch
        except UnknownStation as error:
            raise HTTPException(404, f"unknown station {error}") from error
        accepted = sum(book.ingest(event, now) for event in batch.events)
        return IngestResult(accepted=accepted, duplicates=len(batch.events) - accepted)

    @app.post("/api/heartbeats", status_code=204)
    async def heartbeats(beat: Heartbeat, sent_by: Annotated[str | None, Depends(sender)]) -> None:
        require_own(sent_by, beat.node_id)
        try:
            book.heartbeat(beat, clock())
        except UnknownStation as error:
            raise HTTPException(404, f"unknown station {error}") from error

    @app.get("/api/state")
    async def state() -> Snapshot:
        return snapshot()

    @app.get("/api/stream", response_class=EventSourceResponse)
    async def stream() -> AsyncIterable[ServerSentEvent]:
        while True:
            yield ServerSentEvent(data=snapshot(), event="snapshot", retry=2000)
            await asyncio.sleep(STREAM_INTERVAL_S)

    @app.post("/api/alerts/{alert_id}/ack", status_code=204, dependencies=[Depends(from_dashboard)])
    async def acknowledge(alert_id: str) -> None:
        try:
            book.acknowledge(alert_id, clock())
        except UnknownAlert as error:
            raise HTTPException(404, f"unknown alert {alert_id}") from error

    if dashboard is not None and (dashboard / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dashboard, html=True), name="dashboard")
    return app
