import type { StationNode } from "./api";

const PAD = 700;

/** Who hears it, not where it is: one microphone per station gives no bearing or range. */
export function StationMap({ nodes }: { nodes: StationNode[] }) {
  const maxX = Math.max(...nodes.map((n) => n.x_m)) + PAD;
  const maxY = Math.max(...nodes.map((n) => n.y_m)) + PAD;
  const hearing = nodes.filter((n) => n.hearing).map((n) => n.name);
  return (
    <figure className="map">
      <svg
        viewBox={`${-PAD} ${-PAD} ${maxX + PAD} ${maxY + PAD}`}
        role="img"
        aria-label={`Station plan. Hearing a drone: ${hearing.length ? hearing.join(", ") : "none"}`}
      >
        {nodes.map((n) => (
          <g
            key={n.id}
            transform={`translate(${n.x_m} ${n.y_m})`}
            data-hearing={n.hearing}
            data-status={n.status}
          >
            <circle className="ring" r="330" />
            <circle className="post" r="105" />
            {n.status === "offline" && <path className="cross" d="M-60-60 60 60M60-60-60 60" />}
            <text y="330">{n.name}</text>
          </g>
        ))}
        <g className="scale" transform={`translate(${-PAD + 120} ${maxY - 130})`}>
          <path d="M0-50V0H1000V-50" />
          <text x="1090" y="10">
            1 km
          </text>
        </g>
      </svg>
      <figcaption>Invented positions. Shows which stations hear it, not where it is.</figcaption>
    </figure>
  );
}
