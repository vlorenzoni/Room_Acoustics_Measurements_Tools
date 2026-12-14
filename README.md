# Measuring_Scripts

A suite of Python scripts designed for acoustic measurements, sweep generation, and Room Impulse Response (RIR) analysis. This repository provides a standalone workflow for capturing and processing acoustic data without requiring a Digital Audio Workstation (DAW).

## 🚀 Key Features

* **Measurement Suite**: Scripts for generating logarithmic sweeps and synchronized play/record functionality.
* **Acoustic Analysis**: Automated calculation of acoustic parameters including reverberation time (RT), EDT, and octave-band analysis.
* **Calibration Tools**: Specialized scripts for microphone and probe calibration to ensure measurement accuracy.
* **Library Modules**: Custom modules for acoustic feedback simulation and signal processing.

## 📂 Repository Structure

- **`Measuring/`**: Core measurement scripts and hardware interface logic.
- **`Processing/`**: Tools for analyzing captured recordings and calculating RIR parameters.
- **`lib/`**: Shared acoustic utilities and signal processing algorithms.
- **`Recordings/` & `RIRs/`**: Local directories for data storage (configured in `.gitignore`).

## Files in Measuring folder
- **`generateSweep_measure_calculateRIR--singleMic.py`**: Plays a sweep, records one specified microphone, calculates and stores the RIR, and checks the data quality.
- **`generateSweep_measure_calculateRIR--PROBE.py`**: The same for all six probe microphones at once.

Both scripts have `N_REPETITIONS` at the top: `1` = one sweep, `3`–`8` = average that many sweeps (a warm-up sweep is added and disturbed repetitions are rejected; with the probe, a repetition disturbed on any mic is dropped for all mics). Averaged files are saved as `rir_avgN_<timestamp>.wav` / `rir_mic_<A-F>_avgN_<timestamp>.wav`, N = repetitions averaged.

With `N_REPETITIONS > 1`, `REPETITION_MODE` chooses what is done with the good repetitions:
- `"average"` (default): average them — less noise, `+10·log10(N)` dB.
- `"best"`: keep only the repetition with the highest PNR (peak-to-noise ratio), as in Hannes Rosseel's chapel measurements; repetitions that differ from the others are passed over. Files are named `best_repN_`. No noise gain, but not affected if the room changed between sweeps. The plot 'Per-repetition spectrograms' shows the spectrogram of every recorded sweep with its PNR (green = kept, orange = differs, red = rejected), so you can also compare them by eye.

Either way the script checks how similar the repetitions are, per octave band, in the part of the decay used for T20. If the room changed between sweeps (air movement, temperature drift), averaging makes the late decay too weak and T20/T30 too short, mostly at high frequencies; the script then warns and suggests one long sweep or `"best"`.
- **`calibration/`**: Used to evaluate the system audio delay between sending and recording the signal. Need to shortcut the system before measuring.


## 🛠 Setup & Requirements

Ensure you have Python 3.10+ installed. Install the necessary processing libraries:


```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 🙏 Credits

The Exponential Sine Sweep (Farina method) generation and deconvolution code in `lib/sweeps_methods.py` was originally implemented by **Hannes Rosseel** ([@hrosseel](https://github.com/hrosseel)) and is used under the MIT License (see the header of that file).
