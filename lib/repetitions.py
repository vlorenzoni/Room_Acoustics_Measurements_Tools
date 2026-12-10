"""
repetitions.py
==============
Repeated sweeps for the measurement scripts (N_REPETITIONS setting).

    N_REPETITIONS = 1  → one sweep, as a classic single-sweep measurement
    N_REPETITIONS > 1  → a warm-up sweep followed by N_REPETITIONS sweeps in one
                         continuous play+record stream. The warm-up sweep is
                         discarded (it absorbs the interface start-up), the
                         disturbed repetitions are rejected, and the raw
                         recordings of the good ones are averaged per mic.
                         The averaged recording is then deconvolved once —
                         RIRs are never averaged directly.

A repetition disturbed on any mic is rejected for all mics, so every mic
averages the same repetitions.

Functions
---------
    make_playback(sweep, sweep_len, n_repetitions)
    print_settings(n_repetitions, t_sweep, t_idle, total_s)
    split_repetitions(recording, period_len, n_repetitions)
    reject_disturbed(slices, sweep_len, fs, mic_names)
    print_rejections(log, n_good, multi_mic)
    plot_repetition_spectrograms(slices, log, sweep_len, fs, mic_labels)
"""

import numpy as np
import matplotlib.pyplot as plt

# ── thresholds ───────────────────────────────────────────────────────────────
OUTLIER_THRESHOLD_DB = 2.0   # dB  - total energy of a repetition (on any mic) deviating more than this
                             #       from that mic's typical repetition → rejected. Tight, because noise
                             #       during the sweep smears over the whole RIR after deconvolution.
LOCAL_TRANSIENT_DB   = 10.0  # dB  - a window of the silence after the sweep this much louder than the
                             #       same window in the other repetitions → rejected (door, footstep).
                             #       The sweep end and the decay repeat in every repetition and cancel.
LOCAL_WINDOW_SEC     = 0.5   # s   - window length for that short-noise check
IDLE_NOISE_LEVEL     = 1e-5  # -100 dBFS noise in the silences: prevents the mute-relay click of the
                             #       RME Fireface after 1-2 s of digital silence. 0.0 disables it.
MIN_GOOD             = 3     # fewest good repetitions accepted when averaging


def make_playback(sweep: np.ndarray, sweep_len: int, n_repetitions: int,
                  idle_noise_level: float = IDLE_NOISE_LEVEL) -> np.ndarray:
    """One sweep, or a warm-up sweep + n_repetitions sweeps back to back."""
    n_periods  = 1 if n_repetitions == 1 else n_repetitions + 1
    period_len = len(sweep)
    playback   = np.tile(sweep, n_periods).astype(float)
    if idle_noise_level > 0:
        rng = np.random.default_rng(seed=0)
        for i in range(n_periods):
            a, b = i * period_len + sweep_len, (i + 1) * period_len
            playback[a:b] += idle_noise_level * rng.standard_normal(b - a)
    return playback


def print_settings(n_repetitions: int, t_sweep: float, t_idle: float, total_s: float) -> None:
    print("Measurement settings:")
    print(f"  Each sweep lasts {t_sweep} s, followed by {t_idle} s of silence (T_SWEEP, T_IDLE)")
    if n_repetitions == 1:
        print("  One sweep (N_REPETITIONS = 1, no averaging)")
    else:
        print(f"  {n_repetitions + 1} sweeps are played: the first only warms up the audio interface,")
        print(f"  the other {n_repetitions} are averaged (N_REPETITIONS)")
    print(f"  Total duration: {total_s:.0f} s — keep the room quiet until it is finished")


def split_repetitions(recording: np.ndarray, period_len: int, n_repetitions: int) -> list:
    """Split a (samples, mics) recording into repetitions, skipping the warm-up sweep."""
    if n_repetitions == 1:
        return [recording[:period_len]]
    slices = []
    for i in range(1, n_repetitions + 1):
        chunk = recording[i * period_len:(i + 1) * period_len]
        if len(chunk) < period_len:
            print(f"  ⚠️  Repetition {i} was cut short (the recording ended early) — not used.")
            continue
        slices.append(chunk)
    if len(slices) < MIN_GOOD:
        raise RuntimeError(f"Only {len(slices)} complete repetition(s) were recorded instead of "
                           f"{n_repetitions}: the recording ended early. Run the measurement again.")
    return slices


def reject_disturbed(slices: list, sweep_len: int, fs: int, mic_names: list):
    """
    Check every repetition on every mic.

    Returns
    -------
    good         : indices of the good repetitions
    log          : list of (repetition number, deviation in dB, status text)
    idle_peak_db : (repetitions, mics) array, how much louder the loudest short
                   noise in the silence was than in the other repetitions
    """
    window   = int(LOCAL_WINDOW_SEC * fs)
    idle_len = len(slices[0]) - sweep_len
    energies = np.array([np.sum(s ** 2, axis=0) for s in slices])                 # (reps, mics)
    dev_db   = 10 * np.log10((energies + 1e-30) / (np.median(energies, axis=0) + 1e-30))

    starts   = range(0, idle_len - window + 1, window // 2)
    idle_e   = np.array([[np.sum(s[sweep_len + j:sweep_len + j + window] ** 2, axis=0) for j in starts]
                         for s in slices])                                          # (reps, windows, mics)
    idle_ref = np.median(idle_e, axis=0)
    idle_peak_db = np.max(10 * np.log10((idle_e + 1e-30) / (idle_ref + 1e-30)), axis=1)   # (reps, mics)

    multi = len(mic_names) > 1
    def where(mask):
        return (", on mic " + ", ".join(m for m, hit in zip(mic_names, mask) if hit)) if multi else ""

    good, log = [], []
    for i in range(len(slices)):
        worst = float(dev_db[i][np.argmax(np.abs(dev_db[i]))])
        burst = idle_peak_db[i] > LOCAL_TRANSIENT_DB
        loud  = np.abs(dev_db[i]) >= OUTLIER_THRESHOLD_DB
        if burst.any():          # tested first: a loud noise in the silence also raises the total energy
            log.append((i + 1, worst, f"REJECTED ❌ — a short noise in the silence after the sweep, "
                                      f"{idle_peak_db[i].max():.0f} dB louder than in the others"
                                      f"{where(burst)} (door, footstep?)"))
        elif loud.any():
            log.append((i + 1, worst, f"REJECTED ❌ — louder or quieter than the others"
                                      f"{where(loud)} (noise during the sweep?)"))
        else:
            good.append(i)
            log.append((i + 1, worst, "OK ✅"))
    return good, log, idle_peak_db


def print_rejections(log: list, n_good: int, multi_mic: bool = False) -> None:
    print("\nChecking each repetition for disturbances" + (" (on all mics):" if multi_mic else ":"))
    print(f"  (loudness compared with the typical repetition; more than ±{OUTLIER_THRESHOLD_DB:.0f} dB"
          f" = rejected" + ("; a repetition disturbed on any mic is dropped for all mics)" if multi_mic else ")"))
    for n, dev, status in log:
        print(f"  Repetition {n}: {dev:+5.2f} dB  {status}")
    n_rejected = len(log) - n_good
    if n_rejected:
        print(f"  ⚠️  {n_rejected} of the {len(log)} repetitions {'was' if n_rejected == 1 else 'were'} rejected.")
        print("      Look at the plot 'Per-repetition spectrograms' (red title = rejected) to see the disturbance.")
    print(f"  The {n_good} good repetitions are averaged" + (" on every mic.\n" if multi_mic else ".\n"))
    if n_good < MIN_GOOD:
        raise RuntimeError(f"Only {n_good} good repetition(s) left, at least {MIN_GOOD} are needed. "
                           f"The room was too noisy: wait for a quieter moment, remove the noise "
                           f"source, or increase N_REPETITIONS.")


def plot_repetition_spectrograms(slices: list, log: list, sweep_len: int, fs: int,
                                 mic_labels: list) -> None:
    """
    One spectrogram per repetition (rows) and per mic (columns). Each mic (column)
    has its own colour scale, the same for all its repetitions, so a disturbance
    stands out even on a quiet mic. Red title = rejected, dashed line = end of the sweep.
    """
    n_rep, n_mic = len(slices), len(mic_labels)
    fig, axes = plt.subplots(n_rep, n_mic, figsize=(max(12, 3 * n_mic), 1.9 * n_rep + 0.8),
                             sharex=True, sharey=True, squeeze=False)
    images = [[None] * n_mic for _ in range(n_rep)]
    for r, (s, (n, dev, status)) in enumerate(zip(slices, log)):
        rejected = "REJECTED" in status
        for c, label in enumerate(mic_labels):
            ax = axes[r, c]
            images[r][c] = ax.specgram(s[:, c], Fs=fs, NFFT=1024, noverlap=512)
            ax.axvline(sweep_len / fs, color="white", linestyle="--", linewidth=0.8)
            ax.set_title(f"Rep {n}" + (f" — {label}" if n_mic > 1 else "")
                         + (" — rejected" if rejected else ""),
                         color="red" if rejected else "green", fontsize=8)
            ax.tick_params(labelsize=7)
        axes[r, 0].set_ylabel("Hz", fontsize=8)
    for c in range(n_mic):                       # one colour scale per mic: 100 dB below its loudest
        top = max(10 * np.log10(images[r][c][0].max() + 1e-30) for r in range(n_rep))
        for r in range(n_rep):
            images[r][c][3].set_clim(top - 100, top)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]", fontsize=8)
    fig.suptitle("Per-repetition spectrograms" + (f" — {mic_labels[0]}" if n_mic == 1 else " — all mics")
                 + "  |  red title = rejected  |  dashed line = end of the sweep", fontsize=11)
    fig.tight_layout()
