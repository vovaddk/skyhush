import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Alert, Snapshot, StationNode } from "./api";
import { App } from "./App";
import { headline, score, tracePath } from "./format";

const node = (id: string, changes: Partial<StationNode> = {}): StationNode => ({
  id,
  name: id[0]!.toUpperCase() + id.slice(1),
  x_m: 0,
  y_m: 0,
  status: "online",
  last_seen_s_ago: 0.2,
  clock_offset_s: 0,
  level_dbfs: -30,
  inference_ms: 2,
  hearing: false,
  trace: [0.1, null, 0.2, 0.9],
  ...changes,
});

const alert = (changes: Partial<Alert> = {}): Alert => ({
  id: "A0001",
  status: "active",
  confirmed: true,
  nodes: ["alder", "birch"],
  opened_at: 1000,
  last_heard_at: 1010,
  closed_at: null,
  peak_probability: 0.999,
  acknowledged_at: null,
  lost_contact: [],
  ...changes,
});

const snapshot = (changes: Partial<Snapshot> = {}): Snapshot => ({
  now: 1012,
  trace_step_s: 0.5,
  model: "test-model",
  synthetic: true,
  enter_probability: 0.8,
  nodes: [node("alder"), node("birch")],
  alerts: [],
  duplicates_dropped: 3,
  ...changes,
});

describe("headline", () => {
  it("names the stations and says whether the alert is confirmed", () => {
    const one = headline(snapshot({ alerts: [alert()] }), true);
    expect(one.title).toBe("Drone heard at Alder and Birch");
    expect(one.detail).toBe("Confirmed by more than one station, for 12 s.");
    const single = alert({ confirmed: false, nodes: ["alder"] });
    expect(headline(snapshot({ alerts: [single] }), true).detail).toContain("One station only");
  });

  it("does not call the sky quiet when it cannot hear", () => {
    const down = [node("alder", { status: "offline" }), node("birch", { status: "never seen" })];
    expect(headline(snapshot({ nodes: down }), true).title).toBe("No station is reporting");
    const partly = headline(snapshot({ nodes: [node("alder"), down[1]!] }), true);
    expect(partly.detail).toBe("Not covered: Birch.");
    expect(headline(snapshot(), false).title).toBe("Connection lost");
  });
});

it("breaks the trace where readings are missing", () => {
  expect(tracePath([0, null, 1, 0.5], 30, 10)).toBe("M0.0 10.0M20.0 0.0L30.0 5.0");
});

it("never shows full certainty", () => {
  expect([score(1), score(0.82), score(0)]).toEqual(["99", "82", "0"]);
});

describe("App", () => {
  let source: EventTarget & { close: () => void };

  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal(
      "EventSource",
      function () {
        source = Object.assign(new EventTarget(), { close: () => {} });
        return source;
      },
    );
  });
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  const push = (data: Snapshot) =>
    act(() => {
      source.dispatchEvent(new MessageEvent("snapshot", { data: JSON.stringify(data) }));
    });

  it("shows live data, the synthetic label, and sends an acknowledgement", () => {
    const request = vi.fn(() => Promise.resolve(new Response(null, { status: 204 })));
    vi.stubGlobal("fetch", request);
    render(<App />);
    expect(screen.getByText("Waiting for the alert service.")).toBeTruthy();
    push(snapshot({ alerts: [alert()] }));
    expect(screen.getByRole("heading", { level: 1 }).textContent).toContain("Drone heard");
    expect(screen.getByText(/Synthetic audio/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Acknowledge" }));
    expect(request).toHaveBeenCalledWith("/api/alerts/A0001/ack", {
      method: "POST",
      headers: { "X-Requested-With": "skyhush" },
    });
  });

  it("notices a stream that goes silent without an error", () => {
    render(<App />);
    push(snapshot());
    expect(screen.getByText("No drone heard")).toBeTruthy();
    act(() => vi.advanceTimersByTime(5000));
    expect(screen.getByText("Connection lost")).toBeTruthy();
  });
});
