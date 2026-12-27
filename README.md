# skyhush

[![CI](https://github.com/vovaddk/skyhush/actions/workflows/ci.yml/badge.svg)](https://github.com/vovaddk/skyhush/actions/workflows/ci.yml)

**Passive acoustic early warning: listens through a microphone for a small drone and raises an alert.**

> **The model in this repository was trained on synthetic audio only**, and the demo plays synthetic
> audio. Separate models were trained and tested on real recordings from four open datasets. On a
> dataset they had never heard they raised an alarm for only 13 to 15 of 30 drone clips. This is
> not a detector to rely on. The two kinds of result have their own sections below.

skyhush covers the whole path from sound to alert: a data pipeline that refuses leaking splits,
a small PyTorch CNN and a simple baseline, an evaluation written for an alarm and not for a
leaderboard, an ONNX model that a node runs without PyTorch, and a service with a live dashboard
that merges what several stations hear.

It detects and warns, nothing more. There is no localisation, targeting, jamming or
interception, by design.

Python 3.12+ · PyTorch · ONNX Runtime · FastAPI · React 19 · TypeScript · uv · ruff · pyright (strict) · pytest

![Dashboard during a simulated pass: two stations hear the drone](docs/dashboard-alarm.png)

## Try it

Requirements: [uv](https://docs.astral.sh/uv/) and Node 22.12 or newer.

```bash
npm --prefix web ci
npm --prefix web run build
uv run skyhush demo
```

Open http://localhost:8090. Six simulated stations play generated audio through the real
detector. About ten seconds in, a drone passes Alder, Birch and Cedar. Dogwood hears a
motorcycle, Elder wind and Fir a lawnmower. Later Fir loses power, and the dashboard says that
it is not covered. The link also loses some replies on purpose, so nodes send events twice and
the service has to ignore the repeats.

With Docker instead: `docker compose up --build`. If port 8090 is taken, use
`uv run skyhush demo --port 8890`, or set `SKYHUSH_PORT` for Docker.

![The same dashboard later: one station is offline and is named as not covered](docs/dashboard-offline.png)

## Results on synthetic audio

Test split: 30 drone and 335 other recordings of 20 s that were not used for training or for
choosing the threshold. That is 1.81 hours without a drone. Intervals are 95%. The threshold was
picked on validation audio for a goal of at most one false alarm per hour.

| | CNN | Baseline |
| --- | --- | --- |
| Drone recordings that raise an alarm | 30 of 30 (89 to 100%) | 30 of 30 (89 to 100%) |
| False alarms per hour | 1.1 (0.1 to 4.0) | 0.6 (0.0 to 3.1) |
| Detected with added noise as loud as the recording (0 dB) | 30 of 30 | 26 of 30 |
| Detected with noise 5 dB louder | 23 of 30 | 14 of 30 |
| Detected with noise 10 dB louder | 6 of 30 | 1 of 30 |
| Alarms on that noise alone, no drone | 0 of 30 | 0 of 30 |
| Median time from start of recording to alarm | 2.0 s | 2.0 s |
| Average precision, single windows | 1.000 | 0.998 |

The baseline is logistic regression on the mean and spread of each mel band.

![Precision and recall, detection by noise level, calibration and false alarms by sound, on synthetic audio](docs/metrics-synthetic.png)

How to read this:

- **Clean synthetic audio is too easy.** Both models find every drone, so average precision cannot
  tell them apart. The CNN is better only once the added noise is as loud as the recording or louder.
- **The CNN does not have fewer false alarms than the baseline.** It had two in 1.81 hours and the
  baseline one, far too few to compare. All three came from motorcycles.
- **Training again with seeds 1 and 2 on the same data** gave the CNN 0.6 and 1.7 false alarms per
  hour, 30 of 30 detected at 0 dB both times, and 6 and 9 of 30 at -10 dB.
- **It is light enough to run all the time.** On one thread of an Intel i5-13420H a window took
  1.3 ms at the median and 1.9 ms at the 95th percentile. While other programs kept the same
  laptop busy it was 2.1 to 2.6 ms and 4 to 10 ms ([one of those runs](docs/bench.json)). A new
  window comes every 500 ms. It was not measured on a Raspberry Pi or similar board.

## Results on real recordings

These models learned from the ITU ARIS, DroneNoise and MAVD recordings (62 of drones, 36 minutes
in total, and 94 minutes without a drone). The hardest and most telling test is Svanström et al.: other
people, places and microphones, never used for training or for choosing anything. It has 30 drone
clips and 59 clips of helicopters and background, ten seconds each. Ranges are over three training
seeds.

| On Svanström et al. | Average precision | ROC AUC | Drone clips that raise an alarm | Other clips that raise an alarm |
| --- | --- | --- | --- | --- |
| CNN, real recordings | 0.78 to 0.83 | 0.85 to 0.88 | 13 to 15 of 30 | 1 to 4 of 59 |
| CNN, synthetic only | 0.74 to 0.80 | 0.81 to 0.86 | 10 to 16 of 30 | 0 to 2 of 59 |
| Baseline, real recordings | **0.84 to 0.85** | **0.91 to 0.92** | 15 to 16 of 30 | 1 to 3 of 59 |
| Baseline, synthetic only | 0.30 | 0.44 to 0.46 | 0 of 30 | 1 of 59 |

- **For the CNN, no clear advantage of real recordings over synthetic ones was found here.** The
  ranges overlap, and 30 clips are too few to rule out a difference of a useful size.
- **The baseline gained a lot from real recordings and ranks windows best on this set.** With this
  little training data the simple model is the better choice.
- **All alarm counts in this table use thresholds picked on real validation audio**, also for the
  models trained on synthetic sound. With the threshold it was trained with, the synthetic CNN
  detects 16 to 22 of the 30 clips but gives 13 to 20 false alarms per hour on the test streets
  below. Synthetic audio alone did not give a usable threshold.
- The comparison is not perfectly even: 1,000 training steps on real recordings, 600 on synthetic.

![The same four plots for the external recordings, seed 0](docs/metrics-external.png)

The test split of the training datasets, for the CNN trained on real recordings:

| | Three seeds |
| --- | --- |
| ITU ARIS, later part of the same session: drone intervals detected | 4 of 4 each time |
| DroneNoise, a drone type not in training: flights detected | 1 of 4 each time |
| MAVD, streets not in training: false alarms | 0 in 1.38 hours each time (95%: at most 2.7 per hour) |
| All eight drone recordings with real noise at 0 dB | 3 of 8 each time |

- **ITU ARIS proves little.** It is one session at one site, so the model may know the day as well as
  the drone. Its window ROC AUC of 0.999 to 1.000 should be read that way.
- **The unseen drone type is the warning sign.** The CNN missed all three fly-pasts and heard only the
  hovering drone. The CNN trained on synthetic audio heard all four.
- Four recordings per dataset are examples, not rates.

An independent review of the evaluation found two mistakes that are fixed in these numbers. The
noise test had been looping one-second clips, which made it too easy, and alarms could carry over
from one short clip into the next. It also found that some Svanström clips overlap, so they are fewer
than 30 independent recordings, and one file that is there twice, which is now left out.
No model was trained again after the external results had been seen.

## Reproduce the numbers

Synthetic audio:

```bash
uv sync --extra cpu
uv run --no-sync skyhush synth
uv run --no-sync skyhush train
uv run --no-sync skyhush evaluate --figure docs/metrics-synthetic.png
uv run --no-sync skyhush bench
```

`synth`, `train` and `evaluate` took about five minutes together on the laptop above. `synth` writes 850
recordings (about 540 MB) to `data/`. The full table is written to `runs/synthetic/report-test.md`.
For the other seeds: `uv run --no-sync skyhush train --seed 1 --out runs/seed1`, then
`uv run --no-sync skyhush evaluate --run runs/seed1`.

Real recordings (downloads 1.65 GB, needs about 3.5 GB of disk; one training run took five to seven
minutes on a busy laptop):

```bash
uv run --no-sync skyhush fetch --yes
uv run --no-sync skyhush prepare
uv run --no-sync skyhush train --manifest data/field/manifest.jsonl --steps 1000 --out runs/field-seed0
uv run --no-sync skyhush evaluate --manifest data/field/manifest.jsonl --run runs/field-seed0 --split external
uv run --no-sync skyhush evaluate --manifest data/field/manifest.jsonl --run runs/field-seed0 --split test
```

Add `--seed 1` and `--seed 2` for the other models. For the rows "synthetic only", copy `model.onnx`,
`model.json` and `baseline.npz` from a synthetic run to a new folder and evaluate that folder in the
same way. Evaluating the original folder would overwrite its results on synthetic audio.

Seeds are fixed, but a different processor or PyTorch version can change the last digits, and with
them a borderline alarm.

## How it works

```mermaid
flowchart LR
  subgraph Training
    M["manifest.jsonl<br/>source, license, group, split"] --> S["Sampler<br/>noise at a set SNR"]
    S --> C["CNN"] & B["Baseline"]
    C --> P["Calibration and threshold<br/>validation split only"] --> X["model.onnx + model.json"]
  end
  subgraph Node
    A["Audio"] --> R["ONNX Runtime<br/>1 s window every 0.5 s"] --> G["Hysteresis gate"]
  end
  X --> R
  G -->|"events with IDs, heartbeats"| V["FastAPI service<br/>drop repeats, merge, node health"]
  V -->|"server-sent events"| D["React dashboard"]
```

**Splits.** The unit is a group: a recording session, a flight or an uploader. Windows are cut
after the split. [`check_no_leakage`](src/skyhush/manifest.py) stops training and evaluation if
a group or an identical file is in two splits, or if a dataset reserved for external testing
shows up anywhere else.

**Noise goes into both classes.** Drone windows are mixed with other sounds at -10 to 25 dB
SNR, and drone-free windows are mixed too. Otherwise "this sounds like a mix" would be enough to
tell the classes apart.

**The front end is part of the model.** The log-mel transform is a set of fixed convolutions
inside the ONNX graph, so a node sends raw samples and cannot compute features differently from
training. Every window is scaled to the same loudness first, so microphone gain is not a clue.

**One loud window is not an alarm.** The gate opens when 3 of the last 4 windows pass the
threshold, and closes after 6 windows in a row below a lower level. The evaluation runs the same
gate class as the node.

**Alerts.** Two detections are linked if their stations are within 2.5 km and their times within
20 s. Everything connected through such links is one alert, so the result does not depend on the
order in which events arrive. Two stations make it "confirmed". An event that arrives twice counts
once. An acknowledgement covers the stations that were on screen, so an alert that reaches another
station asks for attention again. If a station dies while it is reporting, its detection ends after
10 s and the alert says that contact was lost.

## A bug worth knowing about

The first exported model returned `NaN` for digital silence while PyTorch returned a number.
The exporter had removed a `+ 1e-10` under a square root because it treats an addend that small
as zero. `NaN` is never above a threshold, so a node with a dead microphone would have reported
"no drone" forever. The parity test in [test_model.py](tests/test_model.py) includes silence and
caught it. The model now uses a floor in place of the addend, and the node stops on a score that
is not a number.

## Real recordings

`uv run skyhush fetch` lists four open datasets with their size, source and license, and downloads
nothing until you add `--yes`. Every file is checked against the checksum its publisher lists. No
recording and no model trained on them is in this repository.

| Dataset | Content | License | Size |
| --- | --- | --- | --- |
| [ITU ARIS Lab](https://zenodo.org/records/22682339) | Drones up to about 2 km, background | CC BY 4.0 | 169 MB |
| [DroneNoise, Salford](https://salford.figshare.com/articles/dataset/DroneNoise_Database/22133411) | Overflights of four drone types | CC BY 4.0 | 242 MB |
| [MAVD-traffic](https://zenodo.org/records/4741232) | Long street recordings without drones | CC BY 4.0 | 1,080 MB |
| [Svanström et al.](https://github.com/DroneDetectionThesis/Drone-detection-dataset) | External test only | CC0 | 159 MB |

[prepare.py](src/skyhush/data/prepare.py) fixes the split of every group:

| | Training | Validation | Test |
| --- | --- | --- | --- |
| ITU ARIS | first 65% of the session | next 15% | last 20% |
| DroneNoise | two drone types | a third | a fourth |
| MAVD | one street, one session | same street, other sessions | three other places |
| Svanström et al. | never | never | external test only |

The README of ITU ARIS says that all its one-second pieces overlap by half. The drone pieces do, to
the sample, so they are joined back into whole intervals. The background pieces do not touch each
other. Joining them would have put a jump into every second of the drone-free class only, and a
model could have learned the jump.

Left out on purpose: [DroneAudioDataset](https://github.com/saraalemadi/DroneAudioDataset), whose
license forbids defence, security and surveillance use, the DADS collection, which contains it,
and ESC-50 and AeroSonicDB, which are non-commercial.

## What was checked and what was not

Checked on every push by GitHub Actions: lint, types and tests on Linux and Windows, the whole
pipeline on a small synthetic set, and the Docker image, which has to raise an alert.

Checked by hand, on one Windows 11 laptop:

- Lint, formatting, strict type checking and 94 Python tests, on Python 3.12 and 3.13. Six
  dashboard tests, its lint and its build.
- The commands under "Try it" and the commands of the lint, test, pipeline and dashboard CI jobs, in
  a clean copy without build output, data or installed packages. The demo ran there without PyTorch.
- The demo in headless Chrome: one alert covering three stations, acknowledging it, repeats ignored,
  a station going offline, no console errors, no sideways scrolling at 390 px.
- The exported model against PyTorch, and streaming scores against evaluation scores.
- Download, checksums, preparation, training and evaluation with the real datasets. A search for
  overlapping audio between training and test recordings found none. It covered the drone and
  background recordings, but only 374 of the 1,000 ITU background pieces against the drone intervals.
  The street sessions were told apart by file name only.

Not checked:

- **Live use: any real microphone, any real drone in the air.** Real sound came from files only.
- The node, the service and the demo with a model trained on real recordings.
- Birds, wind, generators, lawnmowers and motorcycles as real recordings. The only real drone-free
  sounds are streets, one outdoor site, helicopters and mixed background.
- Training on a graphics card (`--extra cuda`).
- Runs longer than two minutes, and more than six stations.

## Development

```bash
uv sync --extra cpu
uv run --no-sync ruff check .
uv run --no-sync pyright
uv run --no-sync pytest
npm --prefix web run lint
npm --prefix web test
```

For live reload, keep `uv run skyhush demo` running and start `npm --prefix web run dev`. The page is
then at http://localhost:5190.

## Limits

- The service keeps its state in memory. A restart forgets alerts and seen event IDs.
- Each station can have its own token: `SKYHUSH_NODE_TOKENS="alder=...,birch=..."` with
  `skyhush serve`. A station can then report only for itself. Without the variable anyone who
  reaches the service can post events.
- Reading the dashboard and acknowledging an alert need no login, so keep it on a private network.
  A form on another website cannot acknowledge an alert, but anyone on the network can.
- Links chain. Two drones passing at the same time near neighbouring stations become one alert.
- Station names and positions are invented.

See the [model card](MODEL_CARD.md) for the limits of the model.

## License

[MIT](LICENSE)
