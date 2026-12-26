"""Wire format between nodes, the alert service and the dashboard. Times are Unix seconds."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Id = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]
Probability = Annotated[float, Field(ge=0, le=1)]
Timestamp = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DetectionEvent(Message):
    """One step in the life of a detection. `event_id` makes a resend harmless."""

    event_id: Id
    node_id: Id
    detection_id: Id
    kind: Literal["opened", "updated", "closed"]
    at: Timestamp
    probability: Probability


class WindowReading(Message):
    at: Timestamp
    probability: Probability


class Heartbeat(Message):
    node_id: Id
    sent_at: Timestamp
    level_dbfs: Annotated[float, Field(ge=-200, le=20)]
    inference_ms: Annotated[float, Field(ge=0, le=60_000)]
    readings: Annotated[list[WindowReading], Field(max_length=64)]


class EventBatch(Message):
    events: Annotated[list[DetectionEvent], Field(min_length=1, max_length=100)]


class IngestResult(BaseModel):
    accepted: int
    duplicates: int


class Station(BaseModel):
    """A listening post. Positions are metres on an invented local grid, never coordinates."""

    id: str
    name: str
    x_m: float
    y_m: float


NodeStatus = Literal["online", "late", "offline", "never seen"]


class NodeView(BaseModel):
    id: str
    name: str
    x_m: float
    y_m: float
    status: NodeStatus
    last_seen_s_ago: float | None
    clock_offset_s: float | None
    level_dbfs: float | None
    inference_ms: float | None
    hearing: bool
    trace: list[float | None]


class AlertView(BaseModel):
    id: str
    status: Literal["active", "closed"]
    confirmed: bool
    """More than one station hears it."""
    nodes: list[str]
    opened_at: float
    last_heard_at: float
    closed_at: float | None
    peak_probability: float
    acknowledged_at: float | None
    lost_contact: list[str]
    """Stations that went silent while they were reporting."""


class Snapshot(BaseModel):
    now: float
    trace_step_s: float
    model: str
    synthetic: bool
    enter_probability: float
    nodes: list[NodeView]
    alerts: list[AlertView]
    duplicates_dropped: int
