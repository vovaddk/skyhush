import { useState } from "react";
import { AlertLog } from "./AlertLog";
import { acknowledge, useSnapshot } from "./api";
import { clock, headline, score } from "./format";
import { StationMap } from "./StationMap";
import { Strip } from "./Strip";

export function App() {
  const { snapshot, live } = useSnapshot();
  const [cursor, setCursor] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!snapshot) {
    return (
      <main className="waiting">
        <h1>skyhush</h1>
        <p>Waiting for the alert service.</p>
      </main>
    );
  }

  const { tone, title, detail, alert } = headline(snapshot, live);
  const confirm = (id: string) => {
    setError(null);
    acknowledge(id).catch((e: unknown) =>
      setError(`Could not acknowledge. ${e instanceof Error ? e.message : "Try again."}`),
    );
  };

  return (
    <>
      <header>
        <p className="brand">skyhush</p>
        {snapshot.synthetic && (
          <p className="synthetic">
            Synthetic audio. This model has only heard generated sounds.
          </p>
        )}
        <p className="time">{clock(snapshot.now)} UTC</p>
      </header>
      <main data-live={live}>
        <section className="headline" data-tone={tone}>
          <div role="status">
            <h1>{title}</h1>
            <p>{detail}</p>
          </div>
          {alert &&
            (alert.acknowledged_at === null ? (
              <button type="button" onClick={() => confirm(alert.id)}>
                Acknowledge
              </button>
            ) : (
              <p className="acked">Acknowledged {clock(alert.acknowledged_at)}</p>
            ))}
          {error && <p role="alert">{error}</p>}
        </section>

        <section className="strips" aria-labelledby="strips-title">
          <div className="section-head">
            <h2 id="strips-title">Drone score by station</h2>
            <p>
              <span className="key" aria-hidden="true" /> alarm level{" "}
              {score(snapshot.enter_probability)} of 100, held for 3 of 4 readings
            </p>
          </div>
          <ul>
            {snapshot.nodes.map((node) => (
              <Strip
                key={node.id}
                node={node}
                enter={snapshot.enter_probability}
                cursor={cursor}
                onCursor={setCursor}
              />
            ))}
          </ul>
          <div className="axis" aria-hidden="true">
            <span>90 s ago</span>
            <span style={{ left: "33.33%" }}>60</span>
            <span style={{ left: "66.67%" }}>30</span>
            <span>now</span>
          </div>
        </section>

        <aside>
          <h2>Stations</h2>
          <StationMap nodes={snapshot.nodes} />
          <h2>Alerts</h2>
          <AlertLog alerts={snapshot.alerts} nodes={snapshot.nodes} now={snapshot.now} />
          <p className="foot">
            {snapshot.duplicates_dropped} repeated messages ignored. Model {snapshot.model}.
          </p>
        </aside>
      </main>
    </>
  );
}
