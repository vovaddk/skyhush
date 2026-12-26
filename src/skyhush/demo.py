"""One process that runs the service, the dashboard and six simulated nodes.

All demo audio is synthetic and generated at start. The nodes run the real detector on it.
"""

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from pathlib import Path

import httpx
import numpy as np
import uvicorn

from skyhush.audio import SAMPLE_RATE, FloatArray, peak_limit
from skyhush.detector import ModelCard, OnnxModel
from skyhush.node import Node, paced
from skyhush.service.app import create_app
from skyhush.synth import GENERATORS

LOOP_S = 90
FIR_SILENT_S = (55, 78)
BED_LEVEL = 0.12


def _passage(n: int, centre_s: float, width_s: float, peak_db: float) -> FloatArray:
    """Loudness of something that approaches, peaks and leaves, relative to the background."""
    t = np.arange(n) / SAMPLE_RATE
    db = peak_db - 30 * ((t - centre_s) / width_s) ** 2
    return np.where(db > -30, 10 ** (db / 20), 0.0).astype(np.float32)


def scenario(seed: int = 3) -> dict[str, FloatArray]:
    """One drone passes Alder, Birch and Cedar. The others hear only things that are not drones."""
    n = LOOP_S * SAMPLE_RATE
    beds = np.random.default_rng([seed, 0])
    sounds = np.random.default_rng([seed, 1])
    drone = GENERATORS["drone"](sounds, n)
    tracks: dict[str, FloatArray] = {
        "alder": drone * _passage(n, 18, 16, 14),
        "birch": drone * _passage(n, 28, 16, 16),
        "cedar": drone * _passage(n, 40, 16, 12),
        "dogwood": GENERATORS["motorcycle"](sounds, n)
        * (_passage(n, 22, 10, 15) + _passage(n, 66, 10, 12)),
        "elder": GENERATORS["wind"](sounds, n) * 2.5,
        "fir": GENERATORS["lawnmower"](sounds, n) * _passage(n, 34, 25, 12),
    }
    return {
        name: peak_limit((track + GENERATORS["ambience"](beds, n)) * BED_LEVEL)
        for name, track in tracks.items()
    }


class LossyTransport(httpx.AsyncBaseTransport):
    """Delivers a request but sometimes loses the reply, so the node sends it again.

    This is the ordinary way duplicates appear on a bad radio link.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport, loss: float, seed: int) -> None:
        self._inner = inner
        self._loss = loss
        self._rng = np.random.default_rng(seed)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self._inner.handle_async_request(request)
        if request.url.path == "/api/events" and self._rng.random() < self._loss:
            await response.aread()
            await response.aclose()
            raise httpx.ReadTimeout("reply lost (simulated)", request=request)
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


async def _run_node(node: Node, audio: FloatArray) -> None:
    index = 0
    sender = asyncio.create_task(node.keep_sending())
    try:
        async for chunk, at in paced(audio):
            second = index * len(chunk) / SAMPLE_RATE % LOOP_S
            index += 1
            if node.node_id == "fir" and FIR_SILENT_S[0] <= second < FIR_SILENT_S[1]:
                continue  # power cut: no audio, so no heartbeat either
            node.hear(chunk, at)
    finally:
        sender.cancel()


@contextlib.asynccontextmanager
async def _serving(server: uvicorn.Server) -> AsyncGenerator[None]:
    task = asyncio.create_task(server.serve())
    while not server.started:
        if task.done():
            task.result()
            raise RuntimeError("the service stopped during start-up")
        await asyncio.sleep(0.05)
    try:
        yield
    finally:
        server.should_exit = True
        await task


async def run_demo(
    model_path: Path, *, host: str, port: int, dashboard: Path, seconds: float | None
) -> None:
    card = ModelCard.load(model_path)
    print("Generating synthetic audio for six nodes...", flush=True)
    audio = await asyncio.to_thread(scenario)
    app = create_app(card, dashboard=dashboard)
    server = uvicorn.Server(
        uvicorn.Config(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=2)
    )
    model = OnnxModel(model_path)
    transport = LossyTransport(httpx.AsyncHTTPTransport(), loss=0.15, seed=0)
    async with (
        _serving(server),
        httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", transport=transport, timeout=5
        ) as client,
    ):
        where = f"http://localhost:{port}"
        if (dashboard / "index.html").is_file():
            print(f"Dashboard: {where}   (Ctrl+C stops everything)", flush=True)
        else:
            print(f"Dashboard is not built (see README). API: {where}/api/state", flush=True)
        nodes = [
            asyncio.create_task(_run_node(Node(name, model, card.gate, client), track))
            for name, track in audio.items()
        ]
        done, _ = await asyncio.wait(
            [*nodes, asyncio.create_task(_until_exit(server))],
            timeout=seconds,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for node in nodes:
            node.cancel()
        await asyncio.gather(*nodes, return_exceptions=True)
        for task in done:
            if not task.cancelled() and (error := task.exception()):
                raise error


async def _until_exit(server: uvicorn.Server) -> None:
    while not server.should_exit:
        await asyncio.sleep(0.1)
