import type { Alert, Snapshot, StationNode } from "./api";

export function clock(seconds: number): string {
  return new Date(seconds * 1000).toISOString().slice(11, 19);
}

export function duration(seconds: number): string {
  const whole = Math.max(0, Math.round(seconds));
  return whole < 60 ? `${whole} s` : `${Math.floor(whole / 60)} min ${whole % 60} s`;
}

/** Shown as a score, not a percentage: it is calibrated for an even mix, and drones are rare. */
export function score(probability: number): string {
  return String(Math.min(99, Math.round(probability * 100)));
}

export function stationNames(ids: string[], nodes: StationNode[]): string {
  const names = ids.map((id) => nodes.find((n) => n.id === id)?.name ?? id);
  return names.length < 2
    ? names.join("")
    : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
}

export interface Headline {
  tone: "alarm" | "calm" | "unknown";
  title: string;
  detail: string;
  alert: Alert | null;
}

export function headline(snapshot: Snapshot, live: boolean): Headline {
  if (!live) {
    return {
      tone: "unknown",
      title: "Connection lost",
      detail: `Last update at ${clock(snapshot.now)} UTC. What you see below is old.`,
      alert: null,
    };
  }
  const active = snapshot.alerts.filter((a) => a.status === "active");
  const alert = active[0];
  if (alert) {
    const more = active.length > 1 ? ` ${active.length - 1} more active.` : "";
    return {
      tone: "alarm",
      title: `Drone heard at ${stationNames(alert.nodes, snapshot.nodes)}`,
      detail: `${alert.confirmed ? "Confirmed by more than one station" : "One station only"}, for ${duration(snapshot.now - alert.opened_at)}.${more}`,
      alert,
    };
  }
  const deaf = snapshot.nodes.filter((n) => n.status === "offline" || n.status === "never seen");
  if (deaf.length === snapshot.nodes.length) {
    return {
      tone: "unknown",
      title: "No station is reporting",
      detail: "Silence here does not mean the sky is quiet.",
      alert: null,
    };
  }
  return {
    tone: "calm",
    title: "No drone heard",
    detail: deaf.length
      ? `Not covered: ${stationNames(deaf.map((n) => n.id), snapshot.nodes)}.`
      : `${snapshot.nodes.length} stations listening.`,
    alert: null,
  };
}

/** SVG path for the trace. A missing reading breaks the line instead of bridging it. */
export function tracePath(trace: (number | null)[], width: number, height: number): string {
  const step = width / Math.max(1, trace.length - 1);
  let pen = false;
  let path = "";
  trace.forEach((value, i) => {
    if (value === null) {
      pen = false;
      return;
    }
    path += `${pen ? "L" : "M"}${(i * step).toFixed(1)} ${((1 - value) * height).toFixed(1)}`;
    pen = true;
  });
  return path;
}
