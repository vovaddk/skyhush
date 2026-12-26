import { useId } from "react";
import type { StationNode } from "./api";
import { score, tracePath } from "./format";

const WIDTH = 900;
const HEIGHT = 60;

const STATUS_MARK = { online: "●", late: "◐", offline: "✕", "never seen": "○" } as const;

interface Props {
  node: StationNode;
  enter: number;
  cursor: number | null;
  onCursor: (index: number | null) => void;
}

export function Strip({ node, enter, cursor, onCursor }: Props) {
  const clip = useId();
  const path = tracePath(node.trace, WIDTH, HEIGHT);
  const last = node.trace.findLast((v) => v !== null) ?? null;
  const shown = cursor === null ? null : (node.trace[cursor] ?? null);
  const slots = node.trace.length;
  const limit = (1 - enter) * HEIGHT;
  const reachable = node.status === "online" || node.status === "late";

  return (
    <li className="strip" data-hearing={node.hearing} data-status={node.status}>
      <div className="strip-label">
        <h3>{node.name}</h3>
        <p className="status">
          <span aria-hidden="true">{STATUS_MARK[node.status]}</span>{" "}
          {node.hearing ? "hears a drone" : node.status}
        </p>
        {Math.abs(node.clock_offset_s ?? 0) > 5 && <p className="status">clock is off</p>}
      </div>
      <div
        className="paper"
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          const at = Math.round(((e.clientX - box.left) / box.width) * (slots - 1));
          onCursor(Math.min(slots - 1, Math.max(0, at)));
        }}
        onPointerLeave={() => onCursor(null)}
      >
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          preserveAspectRatio="none"
          role="img"
          aria-label={`${node.name}: drone score out of 100 over the last 90 seconds, now ${last === null ? "no reading" : score(last)}`}
        >
          <defs>
            <clipPath id={clip}>
              <rect x="0" y="-4" width={WIDTH} height={limit + 4} />
            </clipPath>
          </defs>
          <line className="limit" x1="0" x2={WIDTH} y1={limit} y2={limit} />
          <path className="ink" d={path} />
          <path className="ink over" d={path} clipPath={`url(#${clip})`} />
        </svg>
        {cursor !== null && (
          <span className="cursor" style={{ left: `${(cursor / (slots - 1)) * 100}%` }}>
            <b data-side={cursor > slots * 0.85 ? "left" : "right"}>
              {shown === null ? "no data" : score(shown)}
            </b>
          </span>
        )}
      </div>
      <dl className="readout">
        <div>
          <dt>Score</dt>
          <dd>{reachable && last !== null ? score(last) : "none"}</dd>
        </div>
        <div>
          <dt>Level</dt>
          <dd>{reachable && node.level_dbfs !== null ? `${Math.round(node.level_dbfs)} dB` : "none"}</dd>
        </div>
      </dl>
    </li>
  );
}
