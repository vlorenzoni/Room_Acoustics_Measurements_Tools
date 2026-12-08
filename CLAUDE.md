# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Scripts import `from lib import ...`, but `python Measuring/foo.py` puts only the script's own folder on `sys.path`, so the repo root must be on `PYTHONPATH`. VS Code does this via `"python.terminal.useEnvFile": true` (the `.env` file); from a plain shell, run from the repository root with `PYTHONPATH=.` (script names contain hyphens, so `python -m` is not an option):

```bash
PYTHONPATH=. python Measuring/generateSweep_measure_calculateRIR--singleMic.py
PYTHONPATH=. python Measuring/generateSweep_measure_calculateRIR--PROBE.py
PYTHONPATH=. python Measuring/calibration.py
PYTHONPATH=. python Processing/calculate_reverberation_times.py
PYTHONPATH=. python Processing/simple_plots.py
```

The virtual environment is at `.venv/` (Python 3.14). The `.env` file is present but its contents are private — do not read it.

**File access scope:** only look at files in this repository, its subfolders, and the folders above it. Do not read or search anywhere else on the computer (e.g. `~/Downloads`, `/opt`, `/tmp`, system folders). If a script references a path outside that scope, report it instead of inspecting it. Run test scripts from the repo root, not from a temp folder.

There is no test suite, linter, or build step. Measurement scripts require the physical audio interface; changes to `lib/` can only be sanity-checked by running a Processing script on existing WAVs in `RIRs/` / `Recordings/`.

## Architecture overview

This is a standalone acoustic measurement suite — no DAW required. The workflow is:

1. **Calibrate** (`Measuring/calibration.py`) — plays an impulse through a shortcircuited speaker→mic path, finds the round-trip latency in samples, and stores the WAV in `Calibration/`. The printed `offset_samples` value must be copied manually into the measurement scripts as `OFFSET`.

2. **Measure** (choose one script based on setup):
   - `generateSweep_measure_calculateRIR--singleMic.py` — single mic
   - `generateSweep_measure_calculateRIR--PROBE.py` — 6-mic probe array, all mics record the same sweeps; prints full reports only for mics with a problem, plus a summary table

   Both use `N_REPETITIONS` (1 = single sweep, more = averaged; see below).

   Each script: generates an ESS (Farina method) via `lib.sweeps_methods.ess_gen_farina`, plays+records simultaneously via `sounddevice.playrec`, deconvolves via `lib.sweeps_methods.ess_parse_farina`, saves recordings to `Recordings/pos_<position>/` and RIRs to `RIRs/pos_<position>/`, then runs quality checks.

3. **Process** (`Processing/`):
   - `calculate_reverberation_times.py` — loads a RIR WAV, calls `lib.acoustics.rt` to compute T20/T30 per octave band (ISO 3382-1)
   - `simple_plots.py` — quick waveform/spectrogram plots for a recording file (imports `lib.acoustics.rt` but doesn't call it)
   - `create_figures_latex-report.py` — batch per-octave parameter figures/tables into `Report/Figures` and `Report/Latex` (uses SciencePlots styles). Uses `lib.acoustics`; it band-filters with `octavefilter` itself and calls `rt(..., bands=[])` per band to get a single broadband T20 from each filtered signal.

## Library modules (`lib/`)

| Module | Role |
|---|---|
| `sweeps_methods.py` | ESS generation (Farina + Novak + perfect sweep), deconvolution. Original implementation by Hannes Rosseel (https://github.com/hrosseel), MIT-licensed |
| `acoustics.py` | ISO 3382-1 RT/EDT/C80/D50/Ts/DRR, Schroeder EDC, Lundeby noise estimation |
| `acoustics_original.py` | Older version (no Lundeby, no band-filter time reversal) — no longer imported by any script |
| `measurement_quality.py` | `check_recording()`, `check_rir()`, `check_all()`, `check_folder()` — SNR, clipping, sweep presence, truncation diagnostics; `recommend_actions()` prints the "WHAT TO DO NEXT" advice |
| `repetitions.py` | `N_REPETITIONS` handling: playback with warm-up sweep, splitting, rejecting disturbed repetitions, per-repetition spectrograms |
| `py_octave_band.py` | Octave/third-octave band filtering |

`acoustics.py` is the canonical acoustics module; use it for new code.

**Attribution:** the Farina ESS code in `sweeps_methods.py` was originally written by Hannes Rosseel (https://github.com/hrosseel). Keep the copyright and MIT license header at the top of that file intact when editing it, and keep the credit in the README.

## Key constants and conventions

- **SAMPLE_RATE**: always 48000 Hz
- **OFFSET**: integer sample count measured by `calibration.py` — currently ~9309–9311 samples for the Fireface UFX+ setup. Only applied when `causality=True` in `ess_parse_farina`.
- **Audio device**: `"Fireface UFX+"` (RME). The probe script routes channels 31–36 (RME 12Mic expansion card slots 1–6).
- **`N_REPETITIONS`** (both measurement scripts, logic in `lib/repetitions.py`): `1` = single sweep. `>1` = a warm-up sweep is prepended and discarded, disturbed repetitions are rejected (a repetition disturbed on any mic is rejected for all mics), the raw recordings are averaged, then deconvolved once — never average RIRs directly. Averaged files get `avgN_` in their name.
- **Data directories** (`Recordings/`, `RIRs/`, `Calibration/`) are gitignored — they hold large WAV files.

## Processing script file selection

`calculate_reverberation_times.py` and `simple_plots.py` have hardcoded file paths at the top. If the path does not exist at runtime, `calculate_reverberation_times.py` falls back to a Tkinter file-picker dialog. Update the `rir_file` / `recordeing_file` variable at the top of the script before running.
