"""
repetitions.py
==============
Repeated sweeps for the measurement scripts (N_REPETITIONS setting).

    N_REPETITIONS = 1  → one sweep, as a classic single-sweep measurement
    N_REPETITIONS > 1  → a warm-up sweep followed by N_REPETITIONS sweeps in one
                         continuous play+record stream. The warm-up sweep is
                         discarded (it absorbs the interface start-up), the
                         disturbed repetitions are rejected, and then
                         (REPETITION_MODE):
                           "average" → the raw recordings of the good ones are
                                       averaged per mic and deconvolved once —
                                       RIRs are never averaged directly.
                           "best"    → only one repetition is kept, as in Hannes
                                       Rosseel's chapel measurements (no noise gain,
                                       but not affected by changes in the room
                                       between sweeps). The spectrograms of all
                                       repetitions are shown first, with the one with
                                       the highest PNR suggested (repetitions that
                                       differ too much from the others are passed
                                       over), and you choose by clicking it in the
                                       plot (Enter = the suggestion). Only that repetition is
                                       deconvolved and saved.

A repetition disturbed on any mic is rejected for all mics, so every mic
uses the same repetitions.

The good repetitions are also compared with each other (compare_repetitions):
if the room changed between sweeps (air movement, temperature drift), the
repetitions no longer line up and averaging makes the late decay too weak, so
T20/T30 come out too short — mostly at high frequencies.

Functions
---------
    make_playback(sweep, sweep_len, n_repetitions)
    print_settings(n_repetitions, t_sweep, t_idle, total_s)
    split_repetitions(recording, period_len, n_repetitions)
    reject_disturbed(slices, sweep_len, fs, mic_names)
    print_rejections(log, n_good, multi_mic, mode)
    compare_repetitions(slices, good, deconvolve, fs, mic_names)
    print_similarity(similarity, mode, multi_mic)
    plot_repetition_spectrograms(slices, log, sweep_len, fs, mic_labels, similarity, mode)
    choose_repetition(similarity, log, plot)
"""

import os
import sys
import select
import warnings
import numpy as np
import matplotlib.pyplot as plt
from lib.acoustics import bandpass_filter
from lib.measurement_quality import rir_pnr, PNR_GOOD_DB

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
MIN_GOOD             = 3     # fewest good repetitions accepted when averaging ("best" needs only 1)
REPETITION_MODES     = ("average", "best")

# ── similarity between repetitions ───────────────────────────────────────────
SIMILARITY_BANDS     = [125, 250, 500, 1000, 2000, 4000, 8000]   # Hz (63 Hz: too few cycles to judge)
SIMILARITY_WARN_DB   = -10.0 # dB  - a repetition's RIR differing from the others by more than this
                             #       (energy of the difference / energy of the RIR, in the stretch of
                             #       the decay used for T20) → the room changed between sweeps.
                             #       At -10 dB averaging 5 repetitions lowers the late decay by about
                             #       0.3 dB, roughly the limit before T20/T30 shift by a noticeable 5 %.
FIT_RANGE_DB         = (-5.0, -25.0)   # stretch of the decay that is compared (the T20 range)
NOISE_TAIL_S         = 1.0   # s   - end of each RIR used to measure (and remove) the noise


def min_good(mode: str) -> int:
    """Fewest good repetitions needed: 3 to average, 1 to keep the best one."""
    return 1 if mode == "best" else MIN_GOOD


def check_mode(mode: str) -> str:
    if mode not in REPETITION_MODES:
        raise ValueError(f'REPETITION_MODE must be "average" or "best", not "{mode}".')
    return mode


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


def split_repetitions(recording: np.ndarray, period_len: int, n_repetitions: int,
                      mode: str = "average") -> list:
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
    if len(slices) < min(min_good(mode), n_repetitions):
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


def print_rejections(log: list, n_good: int, multi_mic: bool = False, mode: str = "average") -> None:
    print("\nChecking each repetition for disturbances" + (" (on all mics):" if multi_mic else ":"))
    print(f"  (loudness compared with the typical repetition; more than ±{OUTLIER_THRESHOLD_DB:.0f} dB"
          f" = rejected" + ("; a repetition disturbed on any mic is dropped for all mics)" if multi_mic else ")"))
    for n, dev, status in log:
        print(f"  Repetition {n}: {dev:+5.2f} dB  {status}")
    n_rejected = len(log) - n_good
    if n_rejected:
        print(f"  ⚠️  {n_rejected} of the {len(log)} repetitions {'was' if n_rejected == 1 else 'were'} rejected.")
        print("      Look at the plot 'Per-repetition spectrograms' (red title = rejected) to see the disturbance.")
    if mode == "average":
        print(f"  The {n_good} good repetitions are averaged" + (" on every mic.\n" if multi_mic else ".\n"))
    else:
        print(f"  You choose which repetition to keep (REPETITION_MODE = \"best\"); the good one with")
        print(f"  the highest PNR is suggested.\n")
    if n_good < min_good(mode):
        raise RuntimeError(f"Only {n_good} good repetition(s) left, at least {min_good(mode)} needed. "
                           f"The room was too noisy: wait for a quieter moment, remove the noise "
                           f"source, or increase N_REPETITIONS.")


def _band_window(band_rir: np.ndarray, noise_n: int) -> tuple:
    """Start and end sample of the T20 stretch (-5 … -25 dB) of a band RIR's decay,
    from its noise-compensated Schroeder curve. (None, None) if it never gets there."""
    e      = band_rir ** 2
    noise  = np.mean(e[-noise_n:])
    onset  = int(np.argmax(e))
    edc    = np.cumsum(np.clip(e[onset:] - noise, 0, None)[::-1])[::-1]
    if edc[0] <= 0:
        return None, None
    edc_db = 10 * np.log10(edc / edc[0] + 1e-30)
    hi, lo = FIT_RANGE_DB
    a = np.argmax(edc_db <= hi)
    b = np.argmax(edc_db <= lo)
    if b <= a or edc_db[b] > lo or onset + b > len(e) - noise_n:
        return None, None            # does not reach -25 dB before the noise area
    return onset + a, onset + b


def compare_repetitions(slices: list, good: list, deconvolve, fs: int, mic_names: list) -> dict:
    """
    How similar are the good repetitions? Each good repetition is deconvolved on
    its own, and per mic and octave band its RIR is compared with each of the other
    repetitions, in the stretch of the decay used for T20:

        difference (dB) = 10·log10( energy of (RIR_i − RIR_j)
                                    / (2 · energy of their mean) )

    (the factor 2 makes it the deviation of one repetition). The value kept for
    repetition i is the median over the others (the lower one of the middle two),
    so a single odd repetition does not make the others look different too.

    The background noise in that stretch (measured in the last second of the
    RIR) is subtracted, so a noisy repetition does not count as "different".
    A stable room gives very low values (-20 dB or lower); air movement or
    temperature drift raise them, first at high frequencies.

    deconvolve : function turning one raw repetition (1-D) into its RIR

    Returns a dict with
        diff_db  : (repetitions, mics, bands) array, NaN = band too noisy to judge
        bands    : the octave bands (Hz)
        worst_db : per band, the largest difference over repetitions and mics
        unstable : bands where worst_db > SIMILARITY_WARN_DB
        pnr_db   : (repetitions, mics) broadband PNR of each repetition's RIR
        low_pnr  : (repetitions, mics) lowest octave-band PNR, low_fc: its band (Hz)
        agrees   : per repetition, True when no band differs too much from the others
        best     : index into `slices` of the repetition kept with "best": the highest
                   lowest-band PNR (worst mic) among the repetitions that agree with
                   the others (among all good ones if none agrees)
    """
    n_mics  = len(mic_names)
    rirs    = np.array([[deconvolve(slices[i][:, m]) for m in range(n_mics)] for i in good])  # (reps, mics, n)
    noise_n = min(int(NOISE_TAIL_S * fs), rirs.shape[-1] // 4)
    k       = len(good)
    diff_db = np.full((k, n_mics, len(SIMILARITY_BANDS)), np.nan)

    for m in range(n_mics):
        for b, fc in enumerate(SIMILARITY_BANDS):
            band = np.array([bandpass_filter(rirs[i, m], fc, fs) for i in range(k)])
            if not band.any():
                continue
            a, z = _band_window(band.mean(axis=0), noise_n)
            if a is None:
                continue
            def energy(x):            # energy in the T20 stretch, background noise subtracted
                return np.sum(x[a:z] ** 2) - np.mean(x[-noise_n:] ** 2) * (z - a)
            pair = np.full((k, k), np.nan)
            for i in range(k):
                for j in range(i + 1, k):
                    r_win = energy((band[i] + band[j]) / 2)
                    if r_win > 0:
                        d_win = energy(band[i] - band[j])
                        pair[i, j] = pair[j, i] = 10 * np.log10(max(d_win, 2e-6 * r_win) / (2 * r_win))
            for i in range(k):
                others = np.sort(pair[i][~np.isnan(pair[i])])
                if len(others):
                    diff_db[i, m, b] = others[(len(others) - 1) // 2]

    with warnings.catch_warnings():                       # all-NaN bands are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        worst_db = np.nanmax(diff_db, axis=(0, 1))
        agrees   = ~np.any(diff_db > SIMILARITY_WARN_DB, axis=(1, 2))
    unstable = [f"{fc} Hz" for fc, v in zip(SIMILARITY_BANDS, worst_db) if v > SIMILARITY_WARN_DB]

    # PNR of every repetition on every mic (same values as the quality report)
    pnr_db  = np.zeros((k, n_mics)); low_pnr = np.zeros((k, n_mics)); low_fc = np.zeros((k, n_mics), int)
    for i in range(k):
        for m in range(n_mics):
            q = rir_pnr(rirs[i, m], fs)
            fc, v = min(q["band_pnr_db"].items(), key=lambda kv: kv[1])
            pnr_db[i, m], low_pnr[i, m], low_fc[i, m] = q["pnr_db"], v, fc
    # "best": highest lowest-band PNR on the worst mic, among the repetitions that agree
    worst_mic_pnr = low_pnr.min(axis=1)
    candidates    = np.flatnonzero(agrees) if agrees.any() else np.arange(k)
    best          = candidates[np.argmax(worst_mic_pnr[candidates])]
    return {"diff_db": diff_db, "bands": SIMILARITY_BANDS, "worst_db": worst_db,
            "unstable": unstable, "agrees": agrees, "good": list(good), "best": good[int(best)],
            "pnr_db": pnr_db, "low_pnr": low_pnr, "low_fc": low_fc}


def print_similarity(sim: dict, mode: str = "average", multi_mic: bool = False) -> None:
    """Table: per good repetition and octave band, how much it differs from the others."""
    bands = sim["bands"]
    print("Checking how similar the repetitions are"
          + (" (worst mic per band):" if multi_mic else ":"))
    print(f"  (typical difference from the other repetitions in the T20 part of the decay, in dB;")
    print(f"   -20 dB or lower = the room was stable, above {SIMILARITY_WARN_DB:.0f} dB = the room changed)")
    print(f"  and the PNR (peak-to-noise ratio) of each repetition's RIR"
          + (" on the worst mic" if multi_mic else "") + ":")
    print("  " + " " * 15 + "".join(f"{(str(fc) if fc < 1000 else f'{fc // 1000}k'):>7}" for fc in bands)
          + "   PNR   lowest band PNR")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_rep = np.nanmax(sim["diff_db"], axis=1)                     # (reps, bands)
    for r, (i, row) in enumerate(zip(sim["good"], per_rep)):
        cells = "".join("      —" if np.isnan(v) else f"{v:6.0f}{'!' if v > SIMILARITY_WARN_DB else ' '}"
                        for v in row)
        m     = int(np.argmin(sim["low_pnr"][r]))                       # worst mic
        low   = f"{sim['low_pnr'][r, m]:3.0f} dB @ {sim['low_fc'][r, m]} Hz"
        kept  = "  ← suggested" if mode == "best" and i == sim["best"] else ""
        print(f"  Repetition {i + 1:<3}{cells}  {sim['pnr_db'][r].min():4.0f}   {low:<16}{kept}")
    print("  (— = too noisy in that band to compare; ! = differs too much; PNR in dB,"
          f" T30 needs {PNR_GOOD_DB})")
    if sim["unstable"]:
        where = ", ".join(sim["unstable"])
        print(f"  ⚠️  The room changed between the sweeps at {where} (air movement, heating or")
        print("      ventilation, people moving?).")
        if mode == "average":
            print("      Averaging these repetitions makes the decay there too weak, so T20/T30")
            print("      may come out too short — see WHAT TO DO NEXT.")
        else:
            print(f"      Only one repetition is used, so the result is not affected by averaging.")
    else:
        print("  ✅ The repetitions agree well: the room was stable"
              + (", averaging is safe." if mode == "average" else "."))
    if mode == "best":
        r = sim["good"].index(sim["best"])
        why = ("the highest lowest-band PNR" + (" among the repetitions that agree with the others"
               if not sim["agrees"].all() and sim["agrees"].any() else "")
               + (" (none agreed with the others, so all were considered)" if not sim["agrees"].any() else ""))
        print(f"  Suggested: repetition {sim['best'] + 1} — {why}: "
              f"{sim['low_pnr'][r].min():.0f} dB.")
        print("  Compare them in the plot 'Per-repetition spectrograms', then choose below.")
    print()


def _set_titles(plot: dict, kept: int = None) -> None:
    """(Re)write the titles of the per-repetition spectrograms; kept = the chosen repetition."""
    log, sim, mode, labels = plot["log"], plot["sim"], plot["mode"], plot["mic_labels"]
    suggested = sim["best"] if (sim and mode == "best") else None
    for r, (n, dev, status) in enumerate(log):
        rejected = "REJECTED" in status
        g        = sim["good"].index(r) if sim and r in sim["good"] else None   # row in sim arrays
        differs  = g is not None and not sim["agrees"][g]
        is_kept  = kept == r
        is_sugg  = suggested == r and kept is None
        tags     = (" — rejected" if rejected else "") + (" — differs" if differs else "")
        if is_kept:
            tags += " — kept" + ("" if r == suggested else " (your choice)")
        elif suggested == r:
            tags += " — suggested"
        colour = ("green" if (is_kept or is_sugg) else "red" if rejected
                  else "darkorange" if differs else "black")
        for c, label in enumerate(labels):
            title = f"Rep {n}" + (f" — {label}" if len(labels) > 1 else "") + tags
            if g is not None:
                title += f"\nPNR {sim['low_pnr'][g, c]:.0f} dB @ {sim['low_fc'][g, c]} Hz"
            plot["axes"][r, c].set_title(title, color=colour, fontsize=8,
                                         fontweight="bold" if (is_kept or is_sugg) else "normal")


def plot_repetition_spectrograms(slices: list, log: list, sweep_len: int, fs: int,
                                 mic_labels: list, sim: dict = None, mode: str = "average") -> dict:
    """
    Spectrogram of each recorded sweep: one row per repetition, one column per mic.
    Each mic (column) has its own colour scale, the same for all its repetitions,
    so a disturbance stands out even on a quiet mic. Dashed line = end of the sweep.

    Titles: red = rejected (disturbance). With `sim` (from compare_repetitions) the
    good repetitions also show the lowest octave-band PNR of their RIR; orange =
    differs from the other repetitions; with mode "best" the suggested one is green
    and bold (after choose_repetition(): the kept one).

    Returns a handle for choose_repetition().
    """
    n_rep, n_mic = len(slices), len(mic_labels)
    fig, axes = plt.subplots(n_rep, n_mic, figsize=(max(12, 3 * n_mic), (2.2 if sim else 1.9) * n_rep + 0.8),
                             sharex=True, sharey=True, squeeze=False)
    images = [[None] * n_mic for _ in range(n_rep)]
    for r, s in enumerate(slices):
        for c in range(n_mic):
            ax = axes[r, c]
            images[r][c] = ax.specgram(s[:, c], Fs=fs, NFFT=1024, noverlap=512)
            ax.axvline(sweep_len / fs, color="white", linestyle="--", linewidth=0.8)
            ax.tick_params(labelsize=7)
        axes[r, 0].set_ylabel("Hz", fontsize=8)
    for c in range(n_mic):                       # one colour scale per mic: 100 dB below its loudest
        top = max(10 * np.log10(images[r][c][0].max() + 1e-30) for r in range(n_rep))
        for r in range(n_rep):
            images[r][c][3].set_clim(top - 100, top)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]", fontsize=8)
    fig.suptitle("Per-repetition spectrograms of the recorded sweeps"
                 + (f" — {mic_labels[0]}" if n_mic == 1 else " — all mics")
                 + "\nred = rejected" + ("  |  orange = differs from the others" if sim else "")
                 + ("  |  green = suggested (highest PNR) / kept" if mode == "best" and sim else "")
                 + "  |  dashed line = end of sweep"
                 + ("\nPNR = lowest octave-band PNR of that repetition's RIR" if sim else ""), fontsize=10)
    plot = {"fig": fig, "axes": axes, "log": log, "sim": sim, "mode": mode, "mic_labels": mic_labels}
    _set_titles(plot)
    fig.tight_layout()
    return plot


_NON_GUI_BACKENDS = {"agg", "pdf", "ps", "svg", "pgf", "cairo", "template"}


def _has_windows() -> bool:
    """True when matplotlib draws real windows (not a file-only or inline backend)."""
    b = plt.get_backend().lower()
    return b not in _NON_GUI_BACKENDS and not b.startswith("module://")


def choose_repetition(sim: dict, log: list, plot: dict) -> int:
    """
    Ask which repetition to keep, while the plot 'Per-repetition spectrograms' is open.
    Answer in the plot window (click a repetition, or press its number key; Enter =
    the suggestion) or, when the script runs in a terminal, by typing the number there.
    The suggestion is the repetition with the highest PNR among those that agree with
    the others. Choosing a rejected repetition needs a second confirmation (choose it
    again). With no way to answer (no plot window and no terminal) the suggestion is
    used. Returns the index into `slices`.
    """
    suggested, n_rep = sim["best"], len(log)
    fig, axes = plot["fig"], plot["axes"]
    gui  = _has_windows() and plt.fignum_exists(fig.number)
    term = sys.stdin.isatty() and os.name != "nt"          # select() on the keyboard: not on Windows
    if not gui and not term:
        print(f"\n  No plot window and no keyboard: keeping the suggested repetition {suggested + 1}.\n")
        choice = suggested
    else:
        state = {"choice": None, "pending": None}

        def pick(r):
            if "REJECTED" in log[r][2] and state["pending"] != r:
                state["pending"] = r
                print(f"\n  Repetition {r + 1} was rejected (a disturbance). "
                      f"Choose it again to keep it anyway, or choose another one.")
                return
            state["choice"] = r

        def on_click(event):
            toolbar = getattr(fig.canvas, "toolbar", None)
            if toolbar is not None and getattr(toolbar, "mode", ""):
                return                              # zooming or panning, not choosing
            for r in range(n_rep):
                if event.inaxes in axes[r]:
                    pick(r)

        def on_key(event):
            if event.key in ("enter", "return"):
                state["choice"] = suggested
            elif event.key and event.key.isdigit() and 1 <= int(event.key) <= n_rep:
                pick(int(event.key) - 1)

        cids = [fig.canvas.mpl_connect("button_press_event", on_click),
                fig.canvas.mpl_connect("key_press_event", on_key)] if gui else []
        where = []
        if gui:
            where.append("in the plot window: click a repetition (or press its number key),"
                         " Enter = the suggestion")
        if term:
            where.append(f"in this terminal: type 1–{n_rep} and press Enter, or just Enter for the suggestion")
        print(f"\nWhich repetition do you want to keep? Suggested: repetition {suggested + 1} (highest PNR,"
              f" green in the plot 'Per-repetition spectrograms').")
        for w in where:
            print(f"  Choose {w}.")
        if term:
            print("  > ", end="", flush=True)

        while state["choice"] is None:
            if gui and plt.fignum_exists(fig.number):
                with warnings.catch_warnings():    # keeps the windows responsive (zoom, pan)
                    warnings.simplefilter("ignore", UserWarning)
                    plt.pause(0.1)
            elif not term:                          # plot closed and no terminal: use the suggestion
                print(f"\n  The plot was closed: keeping the suggested repetition {suggested + 1}.")
                state["choice"] = suggested
                break
            if term and select.select([sys.stdin], [], [], 0 if gui else 0.2)[0]:
                line = sys.stdin.readline()
                if line == "":                      # keyboard input ended
                    term = False
                    continue
                line = line.strip()
                if line == "":
                    state["choice"] = suggested
                elif line.isdigit() and 1 <= int(line) <= n_rep:
                    pick(int(line) - 1)
                else:
                    print(f"  Please type a number from 1 to {n_rep}, or just press Enter.")
                if state["choice"] is None and term:
                    print("  > ", end="", flush=True)
        for cid in cids:
            fig.canvas.mpl_disconnect(cid)
        choice = state["choice"]
        if choice in sim["good"] and not sim["agrees"][sim["good"].index(choice)]:
            print(f"  Note: repetition {choice + 1} differs from the others (the room changed).")
    print(f"  → Keeping repetition {choice + 1}" + (" (the suggestion)." if choice == suggested else ".") + "\n")
    _set_titles(plot, kept=choice)
    fig.canvas.draw_idle()
    return choice
