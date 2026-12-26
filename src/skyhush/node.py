"""A listening node: audio in, detection events and heartbeats out."""

import asyncio
import logging
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx
import numpy as np

from skyhush.audio import HOP, HOP_S, FloatArray, dbfs
from skyhush.detector import GateConfig, OnnxModel, StreamingDetector, WindowScore
from skyhush.service.schema import DetectionEvent, Heartbeat, WindowReading

log = logging.getLogger(__name__)

UPDATE_EVERY = 4  # windows between "still hearing it" messages, i.e. two seconds


@dataclass
class EventLog:
    """Turns window scores into events and keeps them until the service confirms them."""

    node_id: str
    outbox: deque[DetectionEvent] = field(
        default_factory=lambda: deque[DetectionEvent](maxlen=1000)
    )
    _detection_id: str | None = None
    _since_update: int = 0

    def record(self, score: WindowScore, at: float) -> None:
        if score.change == "opened":
            self._detection_id = uuid.uuid4().hex
            self._add("opened", score, at)
        elif score.change == "closed":
            self._add("closed", score, at)
            self._detection_id = None
        elif score.active:
            self._since_update += 1
            if self._since_update >= UPDATE_EVERY:
                self._add("updated", score, at)

    def _add(self, kind: str, score: WindowScore, at: float) -> None:
        self._since_update = 0
        self.outbox.append(
            DetectionEvent.model_validate(
                {
                    "event_id": uuid.uuid4().hex,
                    "node_id": self.node_id,
                    "detection_id": self._detection_id,
                    "kind": kind,
                    "at": at,
                    "probability": score.probability,
                }
            )
        )


class Node:
    """Listening and sending are separate: `hear` never waits for the network."""

    def __init__(
        self, node_id: str, model: OnnxModel, gate: GateConfig, client: httpx.AsyncClient
    ) -> None:
        self.node_id = node_id
        self.log = EventLog(node_id)
        self._detector = StreamingDetector(model, gate)
        self._client = client
        self._readings: deque[WindowReading] = deque(maxlen=64)
        self._level_dbfs = -200.0
        self._inference_ms = 0.0
        self._heard_something = False

    def hear(self, chunk: FloatArray, at: float) -> None:
        """Score a chunk whose last sample was recorded at `at` and queue what to report."""
        started = time.perf_counter()
        scores = list(self._detector.push(chunk))
        elapsed_ms = (time.perf_counter() - started) * 1000
        for score in scores:
            self.log.record(score, at)
            self._readings.append(WindowReading(at=at, probability=score.probability))
        self._level_dbfs = max(-200.0, dbfs(chunk))
        self._inference_ms = elapsed_ms / max(1, len(scores))
        self._heard_something = True

    async def keep_sending(self) -> None:
        while True:
            await self.send()
            await asyncio.sleep(HOP_S)

    async def send(self) -> None:
        """Deliver what is queued, events first. What fails stays queued for the next attempt."""
        for deliver in (self._send_events, self._send_heartbeat):
            try:
                await deliver()
            except httpx.HTTPStatusError as error:
                # A refusal (wrong token, unknown station) will not heal by itself.
                log.warning("%s: the service refused a message: %s", self.node_id, error)
            except httpx.HTTPError as error:
                log.debug("%s: will retry after %r", self.node_id, error)

    async def _send_events(self) -> None:
        if not self.log.outbox:
            return
        batch = list(self.log.outbox)[:100]
        body = {"events": [event.model_dump() for event in batch]}
        response = await self._client.post("/api/events", json=body)
        response.raise_for_status()
        sent = {event.event_id for event in batch}
        while self.log.outbox and self.log.outbox[0].event_id in sent:
            self.log.outbox.popleft()

    async def _send_heartbeat(self) -> None:
        """Only after new audio: a heartbeat vouches for the microphone, not for the process."""
        if not self._heard_something:
            return
        readings = list(self._readings)
        last = readings[-1].at if readings else 0.0
        beat = Heartbeat(
            node_id=self.node_id,
            sent_at=time.time(),
            level_dbfs=self._level_dbfs,
            inference_ms=self._inference_ms,
            readings=readings,
        )
        self._heard_something = False
        response = await self._client.post(
            "/api/heartbeats", content=beat.model_dump_json(), headers=_JSON
        )
        response.raise_for_status()
        while self._readings and self._readings[0].at <= last:
            self._readings.popleft()


_JSON = {"content-type": "application/json"}


async def paced(audio: FloatArray) -> AsyncIterator[tuple[FloatArray, float]]:
    """Loop a recording in real time and stamp each chunk with the time of its last sample.

    The stamp follows the audio, not the moment of processing, so a delay cannot shift events.
    """
    loop = asyncio.get_running_loop()
    wall_minus_loop = time.time() - loop.time()
    chunks = np.split(audio[: len(audio) // HOP * HOP], len(audio) // HOP)
    due = loop.time()
    while True:
        for chunk in chunks:
            due += HOP_S
            await asyncio.sleep(max(0.0, due - loop.time()))
            yield chunk, due + wall_minus_loop
