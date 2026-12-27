# Model card: skyhush-cnn-synthetic

**This model was trained only on sounds made by a computer program. It is not a drone detector
you can rely on.** It exists so that the pipeline, the node and the service can be built, tested
and shown without downloading anything.

## What it is

| | |
| --- | --- |
| Task | One second of mono 16 kHz audio in, calibrated log-odds of "a small drone is audible" out |
| Architecture | Log-mel front end as fixed convolutions, four conv blocks, pooling over time, one output |
| Size | 60,913 trained parameters. The ONNX file is 4.5 MB, almost all of it the fixed Fourier table |
| Training data | 50 synthetic drone and 190 synthetic other recordings of 20 s ([synth.py](src/skyhush/synth.py)) |
| Calibration and threshold | Synthetic validation split only |
| License | MIT, weights included |

## Intended use

Learning, demonstration and as a starting point for a model trained on field recordings.
Detection and warning only. The project does not locate, track, target, jam or intercept
anything, and it does not accept contributions in that direction.

## Do not use it for

- Protecting people or property. A quiet dashboard does not mean a quiet sky.
- Any claim that it works on real drones. The next section shows why.

## How it does on real recordings

Measured with the threshold that is stored in this repository, on recordings from open datasets
([sources and splits](README.md#real-recordings)):

| | |
| --- | --- |
| Svanström et al., drone clips that raise an alarm | 20 of 30 |
| Svanström et al., false alarms on helicopters and background | 7 in 0.16 hours, about 45 per hour (95%: 18 to 93) |
| Street and outdoor recordings, false alarms | 18 in 1.41 hours, about 13 per hour (95%: 8 to 20) |

**The threshold does not carry over from synthetic to real sound.** On synthetic audio it gave about
one false alarm per hour. The README compares this model with others trained on real recordings.
Those are not included here.

## Known limits

- **Synthetic sound is a cartoon.** Four detuned rotors, motor whine and prop wash, made duller
  to suggest distance. Real recordings add echo, Doppler shift, wind on the microphone, other
  airframes and codecs. The section above shows the drop.
- **Quiet or masked drones are missed.** Detection falls off quickly once the noise is louder
  than the drone. The table in the README gives the numbers per noise level.
- **Motorcycles are the main source of false alarms on synthetic audio**, because an engine sweeping through its
  revs passes through rotor-like tones.
- **The false-alarm target is not a guarantee.** The threshold was chosen on 1.22 hours of
  validation audio, so the goal of one per hour allowed a single false alarm there. That is too
  little to pin down the rate. On the synthetic test split the 95% interval is 0.1 to 4.0 per hour.
- **The score reads as a probability only if half of all windows contain a drone**, as in
  calibration. In the field drones are rare, so the same score means a lower chance. The dashboard
  therefore shows it as a score out of 99 and not as a percentage. Decide by the threshold.
- **One microphone per station gives no direction and no distance.**
- Fixed-wing drones, jets and anything without small rotors are outside the training data.
