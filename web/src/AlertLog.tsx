import type { Alert, StationNode } from "./api";
import { clock, duration, score, stationNames } from "./format";

interface Props {
  alerts: Alert[];
  nodes: StationNode[];
  now: number;
}

export function AlertLog({ alerts, nodes, now }: Props) {
  if (!alerts.length) return <p className="empty">No alerts since the service started.</p>;
  return (
    <ol className="log">
      {alerts.slice(0, 6).map((a) => (
        <li key={a.id} data-status={a.status}>
          <p className="log-head">
            <time dateTime={new Date(a.opened_at * 1000).toISOString()}>{clock(a.opened_at)}</time>
            <strong>{stationNames(a.nodes, nodes)}</strong>
          </p>
          <p>
            {a.status === "active" ? "Active" : "Ended"},{" "}
            {duration((a.closed_at ?? now) - a.opened_at)}, peak score {score(a.peak_probability)}
            {a.acknowledged_at !== null && `, acknowledged ${clock(a.acknowledged_at)}`}
          </p>
          {a.lost_contact.length > 0 && (
            <p className="warn">Lost contact with {stationNames(a.lost_contact, nodes)}</p>
          )}
        </li>
      ))}
    </ol>
  );
}
