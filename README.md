# Measuring_Scripts

A suite of Python scripts designed for acoustic measurements, sweep generation, and Room Impulse Response (RIR) analysis. This repository provides a standalone workflow for capturing and processing acoustic data without requiring a Digital Audio Workstation (DAW).

## 🚀 Key Features

* **Measurement Suite**: Scripts for generating logarithmic sweeps and synchronized play/record functionality.
* **Acoustic Analysis**: Automated calculation of acoustic parameters including reverberation time (RT), EDT, and octave-band analysis.
* **Calibration Tools**: Specialized scripts for microphone and probe calibration to ensure measurement accuracy[cite: 3].
* **Library Modules**: Custom modules for acoustic feedback simulation and signal processing[cite: 3].

## 📂 Repository Structure

- **`Measuring/`**: Core measurement scripts and hardware interface logic[cite: 3].
- **`Processing/`**: Tools for analyzing captured recordings and calculating RIR parameters[cite: 3].
- **`lib/`**: Shared acoustic utilities and signal processing algorithms[cite: 3].
- **`Recordings/` & `RIRs/`**: Local directories for data storage (configured in `.gitignore`)[cite: 3].

## Files in Measuring folder
- **`generateSweep_measure_calculateRIR--singleMic.py`**: Plays a sweep, records one specified microphone, calculates and stores the RIR, and checks the data quality.
- **`generateSweep_measure_calculateRIR--PROBE.py`**: The same for all six probe microphones at once.

Both scripts have `N_REPETITIONS` at the top: `1` = one sweep, `3`–`8` = average that many sweeps (a warm-up sweep is added and disturbed repetitions are rejected; with the probe, a repetition disturbed on any mic is dropped for all mics). Averaged files are saved as `rir_avgN_<timestamp>.wav` / `rir_mic_<A-F>_avgN_<timestamp>.wav`, N = repetitions averaged.
- **`calibration/`**: Used to evaluate the system audio delay between sending and recording the signal. Need to shortcut the system before measuring.


## 🛠 Setup & Requirements

Ensure you have Python 3.10+ installed. Install the necessary processing libraries[cite: 3]:


```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 🙏 Credits

The Exponential Sine Sweep (Farina method) generation and deconvolution code in `lib/sweeps_methods.py` was originally implemented by **Hannes Rosseel** ([@hrosseel](https://github.com/hrosseel)) and is used under the MIT License (see the header of that file).
