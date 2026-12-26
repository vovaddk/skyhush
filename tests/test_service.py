import itertools

import pytest
from fastapi.testclient import TestClient

from skyhush.detector import GateConfig, ModelCard
from skyhush.service.app import STATIONS, create_app
from skyhush.service.book import AlertBook, BookConfig
from skyhush.service.schema import DetectionEvent, Heartbeat, WindowReading

ids = itertools.count()


def event(
    node: str, detection: str, kind: str, at: float, p: float = 0.9, event_id: str | None = None
) -> DetectionEvent:
    return DetectionEvent.model_validate(
        {
            "event_id": event_id or f"e{next(ids)}",
            "node_id": node,
            "detection_id": detection,
            "kind": kind,
            "at": at,
            "probability": p,
        }
    )


@pytest.fixture
def book() -> AlertBook:
    return AlertBook(STATIONS)


def test_a_resent_event_changes_nothing(book: AlertBook) -> None:
    first = event("alder", "d1", "opened", 100)
    assert book.ingest(first, 100)
    before = book.alerts()
    assert not book.ingest(first, 101)
    assert book.alerts() == before
    assert book.duplicates_dropped == 1


def test_neighbours_share_an_alert_and_confirm_it(book: AlertBook) -> None:
    book.ingest(event("alder", "d1", "opened", 100, 0.8), 100)
    assert not book.alerts()[0].confirmed
    book.ingest(event("birch", "d2", "opened", 108, 0.95), 108)
    (alert,) = book.alerts()
    assert alert.confirmed and alert.nodes == ["alder", "birch"]
    assert alert.peak_probability == 0.95


def test_far_or_later_detections_open_their_own_alert(book: AlertBook) -> None:
    book.ingest(event("alder", "d1", "opened", 100), 100)
    book.ingest(event("fir", "d2", "opened", 101), 101)
    assert [a.nodes for a in book.alerts()] == [["fir"], ["alder"]]
    book.ingest(event("alder", "d1", "closed", 102), 102)
    book.ingest(event("alder", "d3", "opened", 200), 200)
    assert len(book.alerts()) == 3


def test_a_moving_source_keeps_one_alert_across_stations(book: AlertBook) -> None:
    for i, node in enumerate(["alder", "birch", "cedar"]):
        book.ingest(event(node, "d", "opened", 100 + 12 * i), 100 + 12 * i)
        book.ingest(event(node, "d", "closed", 108 + 12 * i), 108 + 12 * i)
    (alert,) = book.alerts()
    assert alert.nodes == ["alder", "birch", "cedar"]
    assert (alert.status, alert.opened_at, alert.closed_at) == ("closed", 100, 132)


def test_event_order_does_not_matter() -> None:
    events = [
        event("alder", "d1", "opened", 100, 0.7),
        event("alder", "d1", "updated", 102, 0.99),
        event("alder", "d1", "closed", 104, 0.2),
    ]
    results = []
    for order in itertools.permutations(events):
        book = AlertBook(STATIONS)
        for e in order:
            book.ingest(e, 110)
        results.append([a.model_dump() for a in book.alerts()])
    assert all(r == results[0] for r in results)
    assert results[0][0]["status"] == "closed" and results[0][0]["peak_probability"] == 0.99


def grouping(events: list[DetectionEvent]) -> list[tuple[str, ...]]:
    book = AlertBook(STATIONS)
    for e in events:
        book.ingest(e, 150)
    return sorted(tuple(sorted(a.nodes)) for a in book.alerts())


@pytest.mark.parametrize(
    "events",
    [
        # Birch links Alder and Cedar, which are too far apart to be linked directly.
        [event(n, "d", "opened", 100 + i) for i, n in enumerate(["alder", "birch", "cedar"])],
        # Birch's end alone looks unrelated to Alder. Its start shows that they overlap in time.
        [
            event("alder", "d", "opened", 100),
            event("alder", "d", "closed", 102),
            event("birch", "d", "opened", 120),
            event("birch", "d", "closed", 140),
        ],
    ],
)
def test_grouping_does_not_depend_on_arrival_order(events: list[DetectionEvent]) -> None:
    groups = {tuple(grouping(list(order))) for order in itertools.permutations(events)}
    assert groups == {(tuple(sorted({e.node_id for e in events})),)}


def test_a_dead_node_times_out_even_if_nobody_is_watching(book: AlertBook) -> None:
    book.ingest(event("alder", "d1", "opened", 100), 100)
    book.ingest(event("birch", "d2", "opened", 5000), 5000)
    assert [(a.nodes, a.confirmed) for a in book.alerts()] == [
        (["birch"], False),
        (["alder"], False),
    ]


def test_a_slow_node_clock_is_not_mistaken_for_lost_contact(book: AlertBook) -> None:
    for i, kind in enumerate(["opened"] + ["updated"] * 10):
        book.ingest(event("alder", "d1", kind, 85 + 2 * i), 100 + 2 * i)
        book.tick(101 + 2 * i)
        (alert,) = book.alerts()
        assert (alert.status, alert.lost_contact) == ("active", [])


def test_a_node_that_dies_mid_alarm_does_not_hold_the_alert_open(book: AlertBook) -> None:
    book.ingest(event("alder", "d1", "opened", 100), 100)
    book.tick(109)
    assert book.alerts()[0].status == "active"
    book.tick(111)
    (alert,) = book.alerts()
    assert (alert.status, alert.lost_contact) == ("closed", ["alder"])
    book.ingest(event("alder", "d1", "updated", 112), 112)
    assert book.alerts()[0].status == "active" and not book.alerts()[0].lost_contact


def test_a_fast_node_clock_cannot_post_into_the_future(book: AlertBook) -> None:
    book.ingest(event("alder", "d1", "opened", 9_999), 100)
    assert book.alerts()[0].opened_at == 100
    book.tick(111)
    assert book.alerts()[0].status == "closed"


def test_old_alerts_are_forgotten_but_active_ones_stay() -> None:
    book = AlertBook(STATIONS, BookConfig(kept_alerts=2, detection_timeout_s=1e9))
    book.ingest(event("fir", "keep", "opened", 0), 0)
    for i in range(1, 5):
        book.ingest(event("alder", f"d{i}", "opened", i * 100), i * 100)
        book.ingest(event("alder", f"d{i}", "closed", i * 100 + 1), i * 100 + 1)
    book.tick(500)
    assert [a.nodes for a in book.alerts()] == [["alder"], ["fir"]]


def test_node_health_follows_the_last_message(book: AlertBook) -> None:
    beat = Heartbeat(
        node_id="alder", sent_at=97, level_dbfs=-40, inference_ms=2,
        readings=[WindowReading(at=100, probability=0.25)],
    )  # fmt: skip
    book.heartbeat(beat, 100)

    def status(now: float) -> str:
        return next(n.status for n in book.nodes(now) if n.id == "alder")

    assert [status(t) for t in (104, 106, 116)] == ["online", "late", "offline"]
    view = book.nodes(100)[0]
    assert view.clock_offset_s == -3
    assert view.trace[-1] == 0.25 and view.trace[-2] is None
    assert next(n.status for n in book.nodes(100) if n.id == "fir") == "never seen"


@pytest.fixture
def client() -> TestClient:
    card = ModelCard("test", "synthetic audio only", True, GateConfig.at(1.0))
    return TestClient(create_app(card, node_token="secret", clock=lambda: 1000.0))


def post(client: TestClient, *events: DetectionEvent, token: str = "secret") -> tuple[int, object]:
    response = client.post(
        "/api/events",
        json={"events": [e.model_dump() for e in events]},
        headers={"X-Node-Token": token},
    )
    return response.status_code, response.json()


def test_api_ingest_state_and_acknowledge(client: TestClient) -> None:
    first = event("alder", "d1", "opened", 1000)
    assert post(client, first, first) == (200, {"accepted": 1, "duplicates": 1})
    state = client.get("/api/state").json()
    assert state["synthetic"] is True and state["duplicates_dropped"] == 1
    alert_id = state["alerts"][0]["id"]
    assert client.post(f"/api/alerts/{alert_id}/ack").status_code == 204
    assert client.get("/api/state").json()["alerts"][0]["acknowledged_at"] == 1000
    assert client.post("/api/alerts/A9999/ack").status_code == 404


def test_api_refuses_bad_input(client: TestClient) -> None:
    good, unknown = event("alder", "d", "opened", 1), event("nowhere", "d", "opened", 1)
    assert post(client, good, token="wrong")[0] == 401
    assert post(client, good, unknown)[0] == 404
    assert client.get("/api/state").json()["alerts"] == []  # the batch was all or nothing
    body = {"events": [good.model_dump() | {"probability": 1.5}]}
    headers = {"X-Node-Token": "secret"}
    assert client.post("/api/events", json=body, headers=headers).status_code == 422
