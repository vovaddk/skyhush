import { useEffect, useState } from "react";

export type NodeStatus = "online" | "late" | "offline" | "never seen";

export interface StationNode {
  id: string;
  name: string;
  x_m: number;
  y_m: number;
  status: NodeStatus;
  last_seen_s_ago: number | null;
  clock_offset_s: number | null;
  level_dbfs: number | null;
  inference_ms: number | null;
  hearing: boolean;
  trace: (number | null)[];
}

export interface Alert {
  id: string;
  status: "active" | "closed";
  confirmed: boolean;
  nodes: string[];
  opened_at: number;
  last_heard_at: number;
  closed_at: number | null;
  peak_probability: number;
  acknowledged_at: number | null;
  lost_contact: string[];
}

export interface Snapshot {
  now: number;
  trace_step_s: number;
  model: string;
  synthetic: boolean;
  enter_probability: number;
  nodes: StationNode[];
  alerts: Alert[];
  duplicates_dropped: number;
}

const STALE_AFTER_MS = 4000;

/** Latest snapshot, and whether the stream is really delivering. EventSource reconnects itself. */
export function useSnapshot(): { snapshot: Snapshot | null; live: boolean } {
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [live, setLive] = useState(false);

  useEffect(() => {
    const source = new EventSource("/api/stream");
    let timer: ReturnType<typeof setTimeout> | undefined;
    source.addEventListener("snapshot", (event) => {
      setSnapshot(JSON.parse((event as MessageEvent<string>).data) as Snapshot);
      setLive(true);
      // A half-open connection raises no error, so silence itself counts as a failure.
      clearTimeout(timer);
      timer = setTimeout(() => setLive(false), STALE_AFTER_MS);
    });
    source.addEventListener("error", () => setLive(false));
    return () => {
      clearTimeout(timer);
      source.close();
    };
  }, []);

  return { snapshot, live };
}

export async function acknowledge(alertId: string): Promise<void> {
  const response = await fetch(`/api/alerts/${encodeURIComponent(alertId)}/ack`, {
    method: "POST",
    headers: { "X-Requested-With": "skyhush" },
  });
  if (!response.ok) throw new Error(`The service answered ${response.status}`);
}
