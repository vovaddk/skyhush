"""Alert logic with no I/O and no clock of its own, so every rule can be tested directly."""

import math
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field

from skyhush.service.schema import (
    AlertView,
    DetectionEvent,
    Heartbeat,
    NodeStatus,
    NodeView,
    Station,
)


@dataclass(frozen=True)
class BookConfig:
    merge_window_s: float = 20.0
    merge_distance_m: float = 2500.0
    detection_timeout_s: float = 10.0
    late_after_s: float = 5.0
    offline_after_s: float = 15.0
    trace_s: float = 90.0
    trace_step_s: float = 0.5
    remembered_events: int = 10_000
    kept_alerts: int = 100
    open_per_node: int = 8
    kept_per_node_and_alert: int = 10


class UnknownStation(LookupError):
    pass


class UnknownAlert(LookupError):
    pass


@dataclass
class _Detection:
    node_id: str
    detection_id: str
    alert_id: str
    opened_at: float
    last_at: float
    received_at: float
    peak: float
    closed_at: float | None = None
    lost: bool = False


@dataclass
class _Alert:
    id: str
    detections: list[_Detection] = field(default_factory=list[_Detection])
    acknowledged_at: float | None = None

    @property
    def nodes(self) -> list[str]:
        ordered = sorted(self.detections, key=lambda d: (d.opened_at, d.node_id))
        return list(dict.fromkeys(d.node_id for d in ordered))

    @property
    def opened_at(self) -> float:
        return min(d.opened_at for d in self.detections)

    @property
    def last_at(self) -> float:
        return max(d.last_at for d in self.detections)

    @property
    def active(self) -> bool:
        return any(d.closed_at is None for d in self.detections)


@dataclass
class _Node:
    station: Station
    seen_at: float | None = None
    clock_offset_s: float | None = None
    level_dbfs: float | None = None
    inference_ms: float | None = None
    slots: dict[int, float] = field(default_factory=dict[int, float])


class AlertBook:
    """Deduplicates events, merges detections into alerts and tracks node health.

    Messages may arrive twice, late or out of order. A detection is therefore a summary that any
    of its events can create or extend. Two detections are linked if they are close in space and
    time, and an alert is everything connected through such links. That makes the grouping a
    property of the set of events, not of the order in which they arrived.
    """

    def __init__(self, stations: Iterable[Station], config: BookConfig | None = None) -> None:
        self.config = config or BookConfig()
        self._nodes = {s.id: _Node(s) for s in stations}
        self._seen: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._detections: dict[tuple[str, str], _Detection] = {}
        self._alerts: OrderedDict[str, _Alert] = OrderedDict()
        self._next_alert = 1
        self.duplicates_dropped = 0

    def _node(self, node_id: str) -> _Node:
        node = self._nodes.get(node_id)
        if node is None:
            raise UnknownStation(node_id)
        return node

    def heartbeat(self, beat: Heartbeat, now: float) -> None:
        node = self._node(beat.node_id)
        node.seen_at = now
        node.clock_offset_s = beat.sent_at - now
        node.level_dbfs = beat.level_dbfs
        node.inference_ms = beat.inference_ms
        step = self.config.trace_step_s
        for reading in beat.readings:
            if reading.at <= now + step:
                node.slots[math.floor(reading.at / step)] = reading.probability
        oldest = math.floor((now - self.config.trace_s) / step)
        node.slots = {k: v for k, v in node.slots.items() if k >= oldest}

    def check_stations(self, events: Iterable[DetectionEvent]) -> None:
        for event in events:
            self._node(event.node_id)

    def ingest(self, event: DetectionEvent, now: float) -> bool:
        """Apply one event. Returns False for a repeat."""
        node = self._node(event.node_id)
        node.seen_at = now
        seen = (event.node_id, event.event_id)  # one node cannot use up the IDs of another
        if seen in self._seen:
            self.duplicates_dropped += 1
            return False
        self._seen[seen] = None
        if len(self._seen) > self.config.remembered_events:
            self._seen.popitem(last=False)

        self.tick(now)
        at = min(event.at, now)  # a node with a fast clock must not post into the future
        key = (event.node_id, event.detection_id)
        detection = self._detections.get(key)
        if detection is None:
            alert = self._new_alert()
            detection = _Detection(
                event.node_id, event.detection_id, alert.id, at, at, now, event.probability
            )
            alert.detections.append(detection)
            self._detections[key] = detection
        detection.opened_at = min(detection.opened_at, at)
        detection.last_at = max(detection.last_at, at)
        detection.received_at = now
        detection.peak = max(detection.peak, event.probability)
        if event.kind == "closed":
            detection.closed_at, detection.lost = at, False
        elif detection.lost:
            detection.closed_at, detection.lost = None, False  # the node came back
        self._limit_open(event.node_id)
        self._join_linked_alerts(detection)
        self._compact(self._alerts[detection.alert_id])
        return True

    def _limit_open(self, node_id: str) -> None:
        """A real node has one open detection at a time. Close the quietest of too many."""
        still_open = sorted(
            (d for d in self._detections.values() if d.node_id == node_id and d.closed_at is None),
            key=lambda d: d.received_at,
        )
        for detection in still_open[: -self.config.open_per_node]:
            detection.closed_at, detection.lost = detection.last_at, True

    def _compact(self, alert: _Alert) -> None:
        """Fold a node's oldest detections together, so that one long alert cannot grow forever."""
        for node_id in alert.nodes:
            own = sorted(
                (d for d in alert.detections if d.node_id == node_id), key=lambda d: d.received_at
            )
            while len(own) > self.config.kept_per_node_and_alert:
                old, into = own.pop(0), own[1]
                into.opened_at = min(into.opened_at, old.opened_at)
                into.last_at = max(into.last_at, old.last_at)
                into.peak = max(into.peak, old.peak)
                if into.closed_at is None or old.closed_at is None:
                    into.closed_at, into.lost = None, False
                else:
                    into.closed_at = max(into.closed_at, old.closed_at)
                    into.lost = into.lost or old.lost
                alert.detections.remove(old)
                del self._detections[old.node_id, old.detection_id]

    def _new_alert(self) -> _Alert:
        alert = _Alert(f"A{self._next_alert:04d}")
        self._next_alert += 1
        self._alerts[alert.id] = alert
        return alert

    def _join_linked_alerts(self, detection: _Detection) -> None:
        """Merge every alert this detection now touches into the oldest of them.

        An acknowledgement covers the stations the operator saw. If the merge adds another one,
        the alert asks for attention again.
        """
        touched = [
            alert
            for alert in self._alerts.values()
            if alert.id == detection.alert_id
            or any(self._linked(detection, other) for other in alert.detections)
        ]
        keep, *rest = touched
        acknowledged = [a for a in touched if a.acknowledged_at is not None]
        covered = {node for a in acknowledged for node in a.nodes}
        for alert in rest:
            for moved in alert.detections:
                moved.alert_id = keep.id
            keep.detections += alert.detections
            del self._alerts[alert.id]
        times = [a.acknowledged_at for a in acknowledged if a.acknowledged_at is not None]
        keep.acknowledged_at = min(times) if times and covered.issuperset(keep.nodes) else None

    def _linked(self, a: _Detection, b: _Detection) -> bool:
        gap = max(a.opened_at, b.opened_at) - min(a.last_at, b.last_at)
        if gap > self.config.merge_window_s:
            return False
        distance = self._distance(self._nodes[a.node_id].station, self._nodes[b.node_id].station)
        return distance <= self.config.merge_distance_m

    @staticmethod
    def _distance(a: Station, b: Station) -> float:
        return math.hypot(a.x_m - b.x_m, a.y_m - b.y_m)

    def tick(self, now: float) -> None:
        """Close detections whose node fell silent, then forget the oldest closed alerts.

        Silence is measured on the service's clock, so a node with a slow clock is not "lost".
        """
        for detection in self._detections.values():
            silent_for = now - detection.received_at
            if detection.closed_at is None and silent_for > self.config.detection_timeout_s:
                detection.closed_at, detection.lost = detection.last_at, True
        excess = len(self._alerts) - self.config.kept_alerts
        for alert in [a for a in self._alerts.values() if not a.active][: max(0, excess)]:
            del self._alerts[alert.id]
            self._detections = {k: d for k, d in self._detections.items() if d.alert_id != alert.id}

    def acknowledge(self, alert_id: str, now: float) -> None:
        alert = self._alerts.get(alert_id)
        if alert is None:
            raise UnknownAlert(alert_id)
        alert.acknowledged_at = alert.acknowledged_at or now

    def _status(self, node: _Node, now: float) -> NodeStatus:
        if node.seen_at is None:
            return "never seen"
        age = now - node.seen_at
        if age > self.config.offline_after_s:
            return "offline"
        return "late" if age > self.config.late_after_s else "online"

    def nodes(self, now: float) -> list[NodeView]:
        step = self.config.trace_step_s
        last = math.floor(now / step)
        slots = range(last - round(self.config.trace_s / step) + 1, last + 1)
        hearing = {d.node_id for d in self._detections.values() if d.closed_at is None}
        return [
            NodeView(
                **node.station.model_dump(),
                status=self._status(node, now),
                last_seen_s_ago=None if node.seen_at is None else round(now - node.seen_at, 1),
                clock_offset_s=node.clock_offset_s,
                level_dbfs=node.level_dbfs,
                inference_ms=node.inference_ms,
                hearing=node_id in hearing,
                trace=[None if (p := node.slots.get(k)) is None else round(p, 3) for k in slots],
            )
            for node_id, node in self._nodes.items()
        ]

    def alerts(self) -> list[AlertView]:
        """Newest first."""
        views = [
            AlertView(
                id=alert.id,
                status="active" if alert.active else "closed",
                confirmed=len(alert.nodes) > 1,
                nodes=alert.nodes,
                opened_at=alert.opened_at,
                last_heard_at=alert.last_at,
                closed_at=None
                if alert.active
                else max(d.closed_at or d.last_at for d in alert.detections),
                peak_probability=max(d.peak for d in alert.detections),
                acknowledged_at=alert.acknowledged_at,
                lost_contact=sorted({d.node_id for d in alert.detections if d.lost}),
            )
            for alert in self._alerts.values()
        ]
        return sorted(views, key=lambda a: a.opened_at, reverse=True)
