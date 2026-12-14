"""
measurement_quality.py
======================
Quality assessment functions for sine-sweep RIR measurements.

Designed to slot into your measurement script after sd.playrec() and
swp.ess_parse_farina(), replacing the ad-hoc plots at the bottom.

Typical usage (drop-in replacement for your existing plots)
-----------------------------------------------------------
    from lib.measurement_quality import check_recording, check_rir, check_all

    # After sd.wait() and inside your mic loop:
    recording_quality = check_recording(
        recording[:, mic_idx],
        sweep=sweep,
        fs=SAMPLE_RATE,
        t_sweep=T_SWEEP,
        t_idle=T_IDLE,
        mic_name=mic_names[mic_idx],
        plot=True,
    )

    rir_quality = check_rir(
        rir,
        fs=SAMPLE_RATE,
        mic_name=mic_names[mic_idx],
        plot=True,
    )

    # Or run everything at once for all channels:
    results = check_all(recording, rirs, mic_names, sweep, SAMPLE_RATE, T_SWEEP, T_IDLE)

Functions
---------
    check_recording(rec, sweep, fs, t_sweep, t_idle, mic_name, plot)
        → checks the raw microphone recording (clipping, SNR, sweep presence)

    check_rir(rir, fs, mic_name, plot, noise_tail_s)
        → checks the deconvolved RIR: SNR and PNR with the noise level from the
          last second, PNR per octave band, decay complete, pre-ringing; plots a
          spectrogram for noise artefacts and the decay curves per octave band

    check_all(recording, rirs, mic_names, sweep, fs, t_sweep, t_idle, plot)
        → runs both checks on every channel and prints a summary table
"""

import math
import textwrap
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from lib.acoustics import OCTAVE_BANDS_HZ, bandpass_filter, energy_decay_curve


# ── thresholds (adjust to your setup) ────────────────────────────────────────

CLIP_THRESHOLD       = 0.99    # fraction of full scale — above = clipping
SNR_GOOD_DB          = 50      # minimum acceptable recording SNR (dB)
SNR_WARN_DB          = 35      # below this → warning
PEAK_GOOD_DBFS       = -6      # recording peak should be below this
PEAK_WARN_DBFS       = -20     # below this the recording may be too quiet
TRUNCATION_MARGIN_DB = 6       # decay this many dB above noise when the noise window starts → not decayed
TAIL_DROP_DB         = 3       # noise window's first half this much louder than its second half → still decaying
NOISE_TAIL_S         = 1.0     # s  - RIR noise level for SNR/PNR is taken from the last second of the RIR
PNR_GOOD_DB          = 45      # dB - enough decay range for T30 (35 dB fit range + 10 dB above noise)
PNR_WARN_DB          = 35      # dB - enough for T20 only (25 dB fit range + 10 dB above noise)
TARGET_PEAK_DBFS     = -12     # dBFS - recording peak to aim for when the advice suggests a gain change
MAX_REPETITIONS      = 8       # most repetitions the advice will suggest (more takes too long in practice)
MAX_SWEEP_S          = 20      # s  - longest sweep the advice will suggest


# ── internal helpers ──────────────────────────────────────────────────────────

def _rms_db(x: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)


def _peak_db(x: np.ndarray) -> float:
    return 20 * np.log10(np.max(np.abs(x)) + 1e-12)


def _noise_floor_db(x: np.ndarray, tail_fraction: float = 0.10) -> float:
    """RMS of the last *tail_fraction* of the signal — assumed to be silence."""
    tail = x[int((1 - tail_fraction) * len(x)):]
    return _rms_db(tail)


def _snr_db(x: np.ndarray, tail_fraction: float = 0.10) -> float:
    return _peak_db(x) - _noise_floor_db(x, tail_fraction)


def _flag(value, good, warn, higher_is_better=True):
    """Return ✅ / ⚠️ / ❌ emoji based on thresholds."""
    if higher_is_better:
        if value >= good:  return "✅"
        if value >= warn:  return "⚠️ "
        return "❌"
    else:
        if value <= good:  return "✅"
        if value <= warn:  return "⚠️ "
        return "❌"


def _smooth_env_db(x: np.ndarray, fs: int, win_ms: float = 10.0) -> np.ndarray:
    """Smoothed energy envelope in dB."""
    win = max(1, int(win_ms * 1e-3 * fs))
    env = np.convolve(x ** 2, np.ones(win) / win, mode='same')
    return 10 * np.log10(env + 1e-12)


# ══════════════════════════════════════════════════════════════════════════════
#  1. Recording quality check
# ══════════════════════════════════════════════════════════════════════════════

def check_recording(
    rec:       np.ndarray,
    sweep:     np.ndarray,
    fs:        int,
    t_sweep:   float,
    t_idle:    float,
    mic_name:  str  = "",
    plot:      bool = True,
) -> dict:
    """
    Quality checks on the raw microphone recording.

    Checks
    ------
    - Clipping: any samples at or above CLIP_THRESHOLD × full scale
    - Peak level: is the signal loud enough but not too loud?
    - SNR: ratio of sweep peak to pre-sweep noise floor
    - Sweep presence: does the signal contain the expected sweep (via
      cross-correlation peak)? Detects missed trigger, wrong channel, etc.
    - DC offset: mean value of the signal

    Parameters
    ----------
    rec      : 1-D microphone recording (single channel)
    sweep    : the excitation sweep signal played during measurement
    fs       : sample rate in Hz
    t_sweep  : sweep duration in seconds
    t_idle   : silence appended after sweep, in seconds
    mic_name : label for the report (e.g. 'A')
    plot     : if True, show waveform + spectrogram + envelope

    Returns
    -------
    dict with keys: peak_db, noise_floor_db, snr_db, clipped,
                    dc_offset, sweep_found, sweep_lag_s, passed
    """
    label = f"Mic {mic_name}" if mic_name else "Recording"
    rec   = np.asarray(rec, dtype=float)
    n     = len(rec)

    # ── clipping ──────────────────────────────────────────────────────────────
    clip_count   = int(np.sum(np.abs(rec) >= CLIP_THRESHOLD))
    clipped      = clip_count > 0

    # ── levels ───────────────────────────────────────────────────────────────
    peak         = _peak_db(rec)
    # noise floor from a quiet window before the sweep starts
    pre_samples  = max(1, int(0.1 * fs))          # first 100ms
    noise_floor  = _rms_db(rec[:pre_samples])
    snr          = peak - noise_floor

    # ── DC offset ────────────────────────────────────────────────────────────
    dc           = float(np.mean(rec))
    dc_db        = 20 * np.log10(abs(dc) + 1e-12)

    # ── sweep presence via cross-correlation ─────────────────────────────────
    sweep_arr    = np.asarray(sweep, dtype=float)
    if sweep_arr.ndim > 1:
        sweep_arr = sweep_arr[:, 0]
    S            = len(sweep_arr)
    N_cc         = n + S - 1
    cc           = np.fft.irfft(
        np.fft.rfft(rec, n=N_cc) * np.conj(np.fft.rfft(sweep_arr, n=N_cc)),
        n=N_cc,
    )
    lag          = int(np.argmax(np.abs(cc)))
    sweep_lag_s  = lag / fs
    sweep_found  = 0 < sweep_lag_s < (n / fs - t_sweep)

    # ── console report ────────────────────────────────────────────────────────
    print(f"\n{'═'*74}")
    print(f"  RECORDING CHECK — {label}   (the raw microphone signal)")
    print(f"{'═'*74}")
    if clipped:
        level_note = f"❌ too loud: {clip_count} samples hit the maximum (clipping)"
    elif peak > PEAK_GOOD_DBFS:
        level_note = "⚠️  very loud, close to the maximum"
    elif peak < PEAK_WARN_DBFS:
        level_note = "⚠️  too quiet — turn up the microphone gain"
    else:
        level_note = "✅ good"
    print(f"  Loudest moment         : {peak:6.1f} dBFS  {level_note}")
    print(f"                           (0 dBFS is the maximum; aim for about {TARGET_PEAK_DBFS} dBFS)")
    print(f"  Background noise       : {noise_floor:6.1f} dBFS  (just before the sweep starts)")
    print(f"  SNR                    : {snr:6.1f} dB    {_flag(snr, SNR_GOOD_DB, SNR_WARN_DB)}"
          f"  (signal-to-noise ratio: how far the sweep")
    print(f"                           is above the background noise; aim for {SNR_GOOD_DB} dB or more)")
    if sweep_found:
        print(f"  Sweep heard by the mic : yes ✅  (arrives {sweep_lag_s * 1000:.0f} ms after playback starts)")
    else:
        print("  Sweep heard by the mic : NO ❌  — check the input channel, cables and speaker")
    if dc_db > -40:                       # offset above 1 % of full scale
        print(f"  Signal offset          : ⚠️  the signal is shifted away from zero ({dc:+.4f})"
              f" — check the microphone and preamp")

    passed = (not clipped) and (snr >= SNR_WARN_DB) and sweep_found
    print(f"  Result                 : {'✅ OK' if passed else '⚠️  needs attention — see WHAT TO DO NEXT below'}")
    print(f"{'═'*74}")

    if plot:
        _plot_recording(rec, sweep_arr, fs, label, lag, t_sweep, t_idle)

    return {
        "peak_db":       peak,
        "noise_floor_db": noise_floor,
        "snr_db":        snr,
        "clipped":       clipped,
        "clip_count":    clip_count,
        "dc_offset":     dc,
        "sweep_found":   sweep_found,
        "sweep_lag_s":   sweep_lag_s,
        "passed":        passed,
    }


def _plot_recording(rec, sweep, fs, label, lag, t_sweep, t_idle):
    t = np.arange(len(rec)) / fs
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), constrained_layout=True)
    fig.suptitle(f"Recording quality — {label}", fontsize=12)

    # waveform
    ax = axes[0]
    ax.plot(t, rec, color="#2196F3", lw=0.5)
    ax.axhline( CLIP_THRESHOLD, color="r", ls="--", lw=0.8, label="Clip threshold")
    ax.axhline(-CLIP_THRESHOLD, color="r", ls="--", lw=0.8)
    if 0 < lag < len(rec):
        ax.axvspan(lag/fs, min((lag + int(t_sweep*fs))/fs, t[-1]),
                   alpha=0.15, color="orange", label="Sweep window")
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform")
    ax.set_xlim(0, t[-1])
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)

    # smoothed envelope in dB
    ax = axes[1]
    env_db = _smooth_env_db(rec, fs)
    ax.plot(t, env_db, color="#4CAF50", lw=0.8)
    ax.set_ylabel("Level (dBFS)")
    ax.set_title("Smoothed energy envelope")
    ax.set_xlim(0, t[-1])
    ax.set_ylim(max(env_db.min(), -120), 5)
    ax.grid(True, alpha=0.3)

    # spectrogram
    ax = axes[2]
    ax.specgram(rec, Fs=fs, NFFT=1024, noverlap=512, cmap="inferno")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Spectrogram")
    ax.set_xlim(0, t[-1])


# ══════════════════════════════════════════════════════════════════════════════
#  2. RIR quality check
# ══════════════════════════════════════════════════════════════════════════════

def rir_pnr(rir: np.ndarray, fs: int, noise_tail_s: float = NOISE_TAIL_S) -> dict:
    """
    PNR (peak-to-noise ratio) of a RIR, broadband and per octave band, with the
    noise taken from the last `noise_tail_s` seconds — the same values check_rir()
    reports. Returns {"pnr_db": float, "band_pnr_db": {fc: float}}.
    """
    rir         = np.asarray(rir, dtype=float)
    n           = len(rir)
    noise_start = n - min(int(noise_tail_s * fs), n // 2)
    noise_power = np.mean(rir[noise_start:] ** 2) + 1e-30
    direct_idx  = int(np.argmax(np.abs(rir)))
    onset       = max(direct_idx - int(0.001 * fs), 0)
    band_pnr    = {}
    for fc in OCTAVE_BANDS_HZ:
        x = bandpass_filter(rir[::-1], fc, fs)[::-1]   # time-reversed: filter ringing ends up before onset
        if np.any(x):
            band_pnr[fc] = 10 * np.log10(np.max(x[onset:] ** 2) / (np.mean(x[noise_start:] ** 2) + 1e-30))
    return {"pnr_db": 10 * np.log10(np.max(rir ** 2) / noise_power), "band_pnr_db": band_pnr}


def check_rir(
    rir:          np.ndarray,
    fs:           int,
    mic_name:     str   = "",
    plot:         bool  = True,
    noise_tail_s: float = NOISE_TAIL_S,
) -> dict:
    """
    Quality checks on a deconvolved Room Impulse Response.

    Checks
    ------
    - Noise level: mean power of the last `noise_tail_s` seconds of the RIR
    - PNR: peak power of the RIR / noise power
    - SNR: mean power from the direct sound to the start of the noise window / noise power
    - PNR per octave band: T30 needs >= 45 dB, T20 >= 35 dB in every band used
    - Decay complete: has the decay reached the noise before the noise window starts?
      If not, the noise estimate includes decay and T_IDLE is too short.
    - Pre-ringing: significant energy before the direct sound (deconv artefact)
    - EDC shape: Schroeder curve and rough RT60 estimate

    Parameters
    ----------
    rir          : 1-D deconvolved room impulse response
    fs           : sample rate in Hz
    mic_name     : label for the report
    plot         : if True, show waveform + spectrogram + EDC, and decay curves per octave band
    noise_tail_s : length in seconds of the noise window at the end of the RIR

    Returns
    -------
    dict with keys: peak_db, noise_floor_db, pnr_db, snr_db, band_pnr_db,
                    direct_idx, direct_time_ms, truncated, pre_ringing_db,
                    rt60_estimate_s, passed
    """
    label = f"Mic {mic_name}" if mic_name else "RIR"
    rir   = np.asarray(rir, dtype=float)
    n     = len(rir)

    # ── noise level from the last second ──────────────────────────────────────
    noise_len   = min(int(noise_tail_s * fs), n // 2)
    noise_start = n - noise_len
    noise_power = np.mean(rir[noise_start:] ** 2) + 1e-30
    noise_floor = 10 * np.log10(noise_power)

    # ── peak / direct sound, PNR and SNR ──────────────────────────────────────
    direct_idx   = int(np.argmax(np.abs(rir)))
    peak         = _peak_db(rir)
    pnr          = 10 * np.log10(np.max(rir ** 2) / noise_power)
    signal_power = np.mean(rir[direct_idx:noise_start] ** 2) if noise_start > direct_idx else noise_power
    snr          = 10 * np.log10(signal_power / noise_power)

    # ── pre-ringing: energy in first half before direct sound ─────────────────
    pre_region  = rir[:max(0, direct_idx - int(0.001 * fs))]  # exclude 1ms before peak
    pre_ringing = _peak_db(pre_region) if len(pre_region) > 0 else -120.0
    pre_ringing_rel = pre_ringing - peak   # should be << 0 for a clean RIR

    # ── decay complete before the noise window? ───────────────────────────────
    # (a) the 100 ms before the noise window is clearly louder than the noise, or
    # (b) the sound is still dying away inside the noise window itself: its first half
    #     is louder than its second half (steady background noise gives about 0 dB)
    pre_noise      = rir[max(direct_idx, noise_start - int(0.1 * fs)):noise_start]
    end_margin     = _rms_db(pre_noise) - noise_floor if len(pre_noise) else 0.0
    half           = noise_len // 2
    tail_drop      = _rms_db(rir[noise_start:noise_start + half]) - _rms_db(rir[noise_start + half:])
    truncated      = end_margin > TRUNCATION_MARGIN_DB or tail_drop > TAIL_DROP_DB
    end_margin     = max(end_margin, tail_drop)

    # ── per octave band: PNR (same noise window) and decay curve ──────────────
    onset    = max(direct_idx - int(0.001 * fs), 0)
    band_pnr = {}
    band_edc = {}
    for fc in OCTAVE_BANDS_HZ:
        x = bandpass_filter(rir[::-1], fc, fs)[::-1]   # time-reversed: filter ringing ends up before onset
        if not np.any(x):
            continue                                    # band above Nyquist
        band_noise    = np.mean(x[noise_start:] ** 2) + 1e-30
        band_pnr[fc]  = 10 * np.log10(np.max(x[onset:] ** 2) / band_noise)
        band_edc[fc], _, _ = energy_decay_curve(x[onset:], fs)

    # ── rough RT60 via Schroeder (noise-compensated, as for the band curves) ──
    edc, _, _      = energy_decay_curve(rir[direct_idx:], fs)
    t_edc          = np.arange(len(edc)) / fs

    i5  = np.where(edc <= -5)[0]
    i25 = np.where(edc <= -25)[0]
    rt60 = (i25[0] - i5[0]) / fs * 3 if (len(i5) and len(i25)) else float('nan')

    # ── console report ────────────────────────────────────────────────────────
    print(f"\n{'═'*74}")
    print(f"  IMPULSE RESPONSE CHECK — {label}   (how the room responds to a short click)")
    print(f"{'═'*74}")
    tail = f"{noise_len/fs:g} s"
    print(f"  Background noise       : {noise_floor:6.1f} dB    (measured in the last {tail}: the grey area in")
    print(f"                           the plot 'Room Impulse Response')")
    print(f"  PNR                    : {pnr:6.1f} dB    {_flag(pnr, PNR_GOOD_DB, PNR_WARN_DB)}  (peak-to-noise ratio: how far the peak")
    print(f"                           is above the noise. It decides how far the decay can be followed")
    print(f"                           before it disappears in the noise: T30 needs {PNR_GOOD_DB} dB, T20 needs {PNR_WARN_DB} dB)")
    print(f"  SNR                    : {snr:6.1f} dB        (here: the average level from the first sound")
    print(f"                           until the grey area, compared with the noise)")
    print("  PNR per frequency band (plot 'Decay curves per octave band', red title = too low):")
    items = [f"{fc:>4} Hz: {v:3.0f} dB{'' if v >= PNR_GOOD_DB else ' ⚠️'}" for fc, v in band_pnr.items()]
    for row in range(0, len(items), 4):
        print("    " + "   ".join(items[row:row + 4]))
    if any(v < PNR_GOOD_DB for v in band_pnr.values()):
        print(f"    ⚠️ = below {PNR_GOOD_DB} dB: T30 is not reliable in that band")
    print("  Noise artefacts        : look at the plot 'Spectrogram' — horizontal lines = hum or")
    print("                           fans, vertical stripes = clicks, bangs or doors")
    print(f"  First sound arrives    : after {direct_idx/fs*1000:.1f} ms  "
          f"(≈ {direct_idx/fs*343:.1f} m speaker → microphone — does that match the real distance?)")
    if len(pre_region) == 0:
        print("  Sound before it        : none ✅")
    else:
        pre_note = "✅" if pre_ringing_rel < -40 else "⚠️  (should be far below the peak — OFFSET may be wrong)"
        print(f"  Sound before it        : {pre_ringing_rel:+.0f} dB compared with the peak  {pre_note}")
    if truncated:
        print(f"  Sound died out in time : NO ⚠️  still dying away (about {end_margin:.0f} dB) in the grey")
        print(f"                           noise area — the silence after the sweep is too short")
    else:
        print(f"  Sound died out in time : yes ✅  (only noise left in the grey area, the last {tail})")
    if np.isfinite(rt60):
        print(f"  Reverberation (rough)  : {rt60:.2f} s  (time for the sound to drop by 60 dB;")
        print(f"                           plot 'Energy Decay Curve', orange line)")
    else:
        print("  Reverberation (rough)  : could not be estimated — too much noise")
    print(f"  Length of the response : {n/fs:.2f} s")

    passed = (pnr >= PNR_WARN_DB) and (not truncated) and (pre_ringing_rel < -30)
    print(f"  Result                 : {'✅ OK' if passed else '⚠️  needs attention — see WHAT TO DO NEXT below'}")
    print(f"{'═'*74}")

    if plot:
        _plot_rir(rir, edc, t_edc, direct_idx, rt60, fs, label,
                  noise_start, band_edc, band_pnr)

    return {
        "peak_db":          peak,
        "noise_floor_db":   noise_floor,
        "pnr_db":           pnr,
        "snr_db":           snr,
        "band_pnr_db":      band_pnr,
        "direct_idx":       direct_idx,
        "direct_time_ms":   direct_idx / fs * 1000,
        "truncated":        truncated,
        "decay_margin_db":  end_margin,
        "pre_ringing_db":   pre_ringing_rel,
        "rt60_estimate_s":  rt60,
        "passed":           passed,
    }


def _plot_rir(rir, edc, t_edc, direct_idx, rt60, fs, label,
              noise_start, band_edc, band_pnr):
    n  = len(rir)
    t  = np.arange(n) / fs

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), constrained_layout=True)
    fig.suptitle(f"RIR quality — {label}", fontsize=12)

    # waveform
    ax = axes[0]
    ax.plot(t, rir, color="#2196F3", lw=0.5)
    ax.axvline(direct_idx / fs, color="r", lw=1.2, ls="--", label="Direct sound")
    ax.axvspan(noise_start / fs, t[-1], color="#888", alpha=0.2,
               label=f"Noise window (last {(n - noise_start) / fs:.1f} s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Room Impulse Response")
    ax.set_xlim(0, t[-1])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # spectrogram — for manual inspection of noise artefacts
    ax = axes[1]
    spec, _, _, im = ax.specgram(rir, Fs=fs, NFFT=1024, noverlap=768, cmap="inferno")
    top = 10 * np.log10(spec.max() + 1e-30)
    im.set_clim(top - 100, top)
    fig.colorbar(im, ax=ax, label="dB")
    ax.axvline(noise_start / fs, color="w", lw=0.8, ls="--")
    ax.set_title("Spectrogram — inspect for noise artefacts "
                 "(horizontal lines = hum / tonal noise, vertical streaks = clicks / transients)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlim(0, t[-1])

    # EDC
    ax = axes[2]
    ax.plot(t_edc, edc, color="#4CAF50", lw=1.2, label="EDC (Schroeder, noise-compensated)")
    ax.axhline(-60, color="r", lw=0.8, ls="--", label="−60 dB")
    if np.isfinite(rt60):
        ax.axvline(rt60, color="orange", lw=1.2, ls="--",
                   label=f"RT60 ≈ {rt60:.2f} s")
    ax.set_ylabel("Level (dB)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Energy Decay Curve")
    ax.set_xlim(0, t_edc[-1])
    ax.set_ylim(-80, 5)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # decay curves per octave band (Lundeby-compensated, as used for RT)
    fig2, axes2 = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
    fig2.suptitle(f"Decay curves per octave band — {label}  "
                  f"(T30 fit range −5…−35 dB; red title = PNR < {PNR_GOOD_DB} dB)", fontsize=12)
    axes2 = axes2.flatten()
    for ax, (fc, band_curve) in zip(axes2, band_edc.items()):
        tb = np.arange(len(band_curve)) / fs
        ax.plot(tb, band_curve, color="#2196F3", lw=1.2)
        ax.axhspan(-35, -5, color="#4CAF50", alpha=0.08)
        ax.axhline(-60, color="#888", lw=0.8, ls=":")
        ax.set_title(f"{fc} Hz — PNR {band_pnr[fc]:.0f} dB", fontsize=9,
                     color="black" if band_pnr[fc] >= PNR_GOOD_DB else "red")
        ax.set_xlim(0, max(tb[-1], 1 / fs))
        ax.set_ylim(-80, 5)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Level (dB)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
    for ax in axes2[len(band_edc):]:
        ax.set_visible(False)


def _print_summary(results: list) -> None:
    """Print a compact summary table for a list of channel results."""
    n_ch = len(results)
    print(f"\n{'═'*74}")
    print(f"  MEASUREMENT SUMMARY — {n_ch} channel(s)")
    print(f"{'═'*74}")
    print(f"  {'Mic':>4}  {'Rec peak':>9}  {'Rec SNR':>8}  "
          f"{'Clip':>5}  {'RIR PNR':>8}  {'RT60':>7}  {'Trunc':>6}  {'Pass':>6}")
    print(f"  {'─'*66}")
    for r in results:
        rq    = r.get("recording") or {}
        iq    = r["rir"] or {}
        trunc = "YES" if iq.get("truncated") else "no"
        r_ok  = rq.get("passed", True)
        i_ok  = iq.get("passed", True)
        ok    = "✅" if (r_ok and i_ok) else "⚠️ "
        rt60  = iq.get("rt60_estimate_s", float("nan"))
        print(f"  {r['mic']:>4}  "
              f"{rq.get('peak_db', float('nan')):>9.1f}  "
              f"{rq.get('snr_db',  float('nan')):>8.1f}  "
              f"{'YES' if rq.get('clipped') else 'no':>5}  "
              f"{iq.get('pnr_db',  float('nan')):>8.1f}  "
              f"{rt60:>7.2f}  "
              f"{trunc:>6}  "
              f"{ok:>6}")
    print(f"{'═'*74}\n")



# ══════════════════════════════════════════════════════════════════════════════
#  3. Advice for the next measurement
# ══════════════════════════════════════════════════════════════════════════════

def recommend_actions(
    results:          list,
    t_sweep:          float,
    t_idle:           float,
    n_repetitions:    int  = 1,
    n_rejected:       int  = 0,
    repetition_mode:  str  = "average",
    unstable_bands:   list = None,
) -> list:
    """
    Print what to change before the next measurement, based on the results of
    check_recording() and check_rir(). Nothing is changed automatically: each
    suggestion names the setting and by how much, so you can choose.

    Parameters
    ----------
    results          : list of {"mic", "recording", "rir"} dicts, as returned by
                       check_all(); "recording" or "rir" may be None
    t_sweep, t_idle  : sweep and idle length used, in seconds
    n_repetitions    : N_REPETITIONS setting (1 = single sweep, more = averaged)
    n_rejected       : repetitions rejected because of a disturbance
    repetition_mode  : REPETITION_MODE setting, "average" or "best" (only with n_repetitions > 1)
    unstable_bands   : octave bands where the repetitions differed too much (the room
                       changed between sweeps), from repetitions.compare_repetitions()

    The advice names the settings at the top of the measurement scripts:
    T_SWEEP, T_IDLE, N_REPETITIONS and REPETITION_MODE.

    Returns
    -------
    list of suggestion strings (empty when no change is needed)
    """
    repeating = n_repetitions > 1                                   # several sweeps played
    averaging = repeating and repetition_mode == "average"          # ... and averaged
    unstable  = unstable_bands or []
    advice = []
    recs = [(r["mic"], r["recording"]) for r in results if r.get("recording")]
    rirs = [(r["mic"], r["rir"]) for r in results if r.get("rir")]

    def names(items):
        return ", ".join(str(m) for m in items)

    # ── setup and input level: fix these before judging the RIR ──────────────
    gain_up = []          # "turn up the gain" advice: printed after the sweep/silence advice
    missing = [m for m, q in recs if not q["sweep_found"]]
    if missing:
        advice.append(f"CHECK THE SETUP — the microphone did not pick up the sweep on {names(missing)}. "
                      f"Check the input channel (mic_channel / input_mapping at the top of the script), "
                      f"the cables, phantom power, and that the speaker is switched on.")
    clipped = [m for m, q in recs if q["clipped"]]
    if clipped:
        advice.append(f"TURN DOWN THE MICROPHONE GAIN (or the speaker VOLUME) — the recording on "
                      f"{names(clipped)} was too loud and clipped. Clipping distorts the result, "
                      f"so repeat this measurement.")
    for m, q in recs:
        if m in missing or m in clipped:
            continue
        if q["peak_db"] > -3:
            advice.append(f"TURN DOWN THE MICROPHONE GAIN on {m} by about "
                          f"{q['peak_db'] - TARGET_PEAK_DBFS:.0f} dB — the loudest moment "
                          f"({q['peak_db']:.1f} dBFS) is very close to the maximum. "
                          f"Aim for about {TARGET_PEAK_DBFS} dBFS.")
        elif q["peak_db"] < PEAK_WARN_DBFS:
            gain_up.append(f"TURN UP THE MICROPHONE GAIN on {m} by about "
                          f"{TARGET_PEAK_DBFS - q['peak_db']:.0f} dB — the recording is very quiet "
                          f"(loudest moment {q['peak_db']:.1f} dBFS). Aim for about {TARGET_PEAK_DBFS} dBFS. "
                          f"If the gain is already at maximum, turn up the speaker instead.")
    if missing or clipped:
        _print_advice(advice)
        return advice

    # ── idle time: has the decay reached the noise before the last second? ───
    not_done = [(m, q) for m, q in rirs if q["truncated"]]
    if not_done:
        rts  = [q["rt60_estimate_s"] for _, q in rirs if np.isfinite(q["rt60_estimate_s"])]
        rt   = max(rts) if rts else t_idle
        pnr  = max(q["pnr_db"] for _, q in rirs)
        need = max(math.ceil(rt * min(pnr, 100) / 60 + NOISE_TAIL_S + 0.5), t_idle + 1)
        margin = max(q["decay_margin_db"] for _, q in not_done)
        how = f"Set T_IDLE = {need} at the top of the script (now {t_idle} s)"
        advice.append(f"MAKE THE SILENCE AFTER EACH SWEEP LONGER — on {names(m for m, _ in not_done)} "
                      f"the room was still ringing (about {margin:.0f} dB) in the grey noise area of the plot "
                      f"'Room Impulse Response', so the noise, PNR and SNR values are not reliable yet. {how}.")

    # ── noise floor: PNR too low for T30 (broadband or any octave band) ───────
    low = []
    for m, q in rirs:
        if q["pnr_db"] < PNR_GOOD_DB:
            low.append((q["pnr_db"], m, "broadband"))
        low += [(v, m, f"{fc} Hz") for fc, v in q["band_pnr_db"].items() if v < PNR_GOOD_DB]
    if low:
        worst   = min(v for v, _, _ in low)
        deficit = PNR_GOOD_DB - worst + 3                 # +3 dB safety margin
        factor  = 10 ** (deficit / 10)
        order   = lambda w: -1.0 if w == "broadband" else float(w.split()[0])
        where   = ", ".join(sorted({w for _, _, w in low}, key=order))
        only_low   = all(w in ("63 Hz", "125 Hz") for _, _, w in low)
        t20_ok     = PNR_WARN_DB <= worst and all(w != "broadband" for _, _, w in low)
        opts = []
        # Order: 1) longer sweep (and silence), 2) microphone gain, 3) more repetitions
        # (worth trying anyway), then speaker, room and T20.
        # Longer sweep: realistic, capped length
        # with several sweeps, every repetition gets longer, so at most double the sweep
        cap   = min(2 * t_sweep, MAX_SWEEP_S) if repeating else MAX_SWEEP_S
        t_new = min(max(math.ceil(t_sweep * factor), t_sweep + 1), cap)
        if t_new > t_sweep:
            gain = 10 * math.log10(t_new / t_sweep)
            opts.append(f"Use a longer sweep: set T_SWEEP = {t_new:g} (now {t_sweep:g} s) "
                        f"— about +{gain:.0f} dB.")
        if not_done:
            opts.append("Make the silence after each sweep longer as well (see above), so the "
                        "noise is measured after the sound has died out.")
        quiet = [(m, q) for m, q in recs if q["peak_db"] < PEAK_WARN_DBFS]
        if quiet:
            if len(recs) == 1:
                up = TARGET_PEAK_DBFS - quiet[0][1]["peak_db"]
                which = f"by about {up:.0f} dB"
            else:                                   # several mics: name each one and its amount
                which = "on " + ", ".join(f"{m} by about {TARGET_PEAK_DBFS - q['peak_db']:.0f} dB"
                                          for m, q in quiet)
            opts.append(f"Turn up the microphone gain {which} (to about {TARGET_PEAK_DBFS} dBFS) "
                        f"and measure again — that alone may solve it.")
        # Repetitions: worth trying anyway, never more than MAX_REPETITIONS
        if unstable:
            pass                    # the room changed between sweeps: averaging is not the answer
        elif repeating and not averaging:
            n_kept = max(n_repetitions - n_rejected, 1)
            opts.append(f'Also worth trying: set REPETITION_MODE = "average" (now "best") — averaging '
                        f'the {n_kept} good repetitions gives about +{10 * math.log10(n_kept):.0f} dB. '
                        f'The repetitions agreed well, so averaging is safe here.')
        elif averaging:
            n_kept = max(n_repetitions - n_rejected, 1)
            n_need = math.ceil(n_kept * factor) + n_rejected
            n_new  = min(n_need, MAX_REPETITIONS)
            if n_new > n_repetitions:
                gain = 10 * math.log10((n_new - n_rejected) / n_kept)
                enough = "" if n_need <= MAX_REPETITIONS else \
                         " Not enough on its own: combine it with the options above."
                opts.append(f"Also worth trying: set N_REPETITIONS = {n_new} "
                            f"(now {n_repetitions}) — about +{gain:.0f} dB.{enough}")
        else:
            n_new = min(max(math.ceil(factor), 3), 5)
            opts.append(f"Also worth trying: average several sweeps, set N_REPETITIONS = {n_new} "
                        f"(now 1) — about +{10 * math.log10(n_new):.0f} dB.")
        opts.append("Make the speaker louder (VOLUME or the amplifier), as long as the recording "
                    "does not clip (loudest moment below about -6 dBFS).")
        opts.append("Make the room quieter: switch off ventilation, fans and computers nearby, "
                    "close doors and windows, measure when nobody is around.")
        if t20_ok:
            note = (" Low frequencies are hard for most speakers, so this is common practice."
                    if only_low else "")
            opts.append(f"Accept it and use T20 instead of T30 for {where}: T20 needs only "
                        f"{PNR_WARN_DB} dB.{note}")
        letters = "abcdefghij"
        advice.append(f"TOO MUCH NOISE to measure T30 reliably in {where} — the PNR there is only "
                      f"{worst:.0f} dB, and T30 needs {PNR_GOOD_DB} dB (see the red "
                      f"titles in the plot 'Decay curves per octave band'). You need "
                      f"about {deficit:.0f} dB more (including a small safety margin). Try in this order:\n"
                      + "\n".join(f"{letters[i]}) {o}" for i, o in enumerate(opts)))

    else:
        advice += gain_up          # no noise problem: the gain advice stands on its own

    # ── latency offset / deconvolution ───────────────────────────────────────
    pre = [(m, q) for m, q in rirs if q["pre_ringing_db"] >= -30]
    if pre:
        advice.append(f"RUN calibration.py AGAIN and update OFFSET — on {names(m for m, _ in pre)} "
                      f"there is sound before the first arrival "
                      f"({max(q['pre_ringing_db'] for _, q in pre):+.0f} dB compared with the peak). "
                      f"That usually means the latency setting is wrong. If it does not go away, "
                      f"lower the speaker VOLUME: the speaker may be distorting.")
    early = [m for m, q in rirs if q["direct_time_ms"] < 0.5]
    if early:
        advice.append(f"CHECK OFFSET — on {names(early)} the first sound arrives right at the start "
                      f"of the response, so part of it may be cut off. Run calibration.py again "
                      f"and update OFFSET.")

    # ── averaging: many repetitions rejected ─────────────────────────────────
    if n_rejected:
        were = "was" if n_rejected == 1 else "were"
        advice.append(f"THE ROOM WAS NOISY — {n_rejected} of the {n_repetitions} repetitions {were} thrown away "
                      f"because of a disturbance (a door, footsteps, talking …). Wait for a quieter "
                      f"moment or remove the noise source, then measure again.")

    # ── repetitions: the room changed between sweeps ─────────────────────────
    if unstable:
        where = ", ".join(unstable)
        if averaging:
            what = ("Averaging repetitions that do not line up makes the late decay too weak, so "
                    "T20/T30 there may come out too short. Options, in this order:\n"
                    f"a) Use one long sweep instead of several short ones: set N_REPETITIONS = 1 and "
                    f"T_SWEEP = {min(t_sweep * n_repetitions, MAX_SWEEP_S):g} (now {t_sweep:g} s).\n"
                    f'b) Keep the repetitions but use only the one with the highest PNR: set REPETITION_MODE = "best".\n'
                    "c) Remove the cause (close windows, switch off ventilation) and measure again.")
        else:
            what = ("Only one repetition (the one with the highest PNR) was used, so this result is not affected, "
                    "but do not switch to averaging under these conditions. A single long sweep "
                    f"(N_REPETITIONS = 1, T_SWEEP = {min(t_sweep * n_repetitions, MAX_SWEEP_S):g}) "
                    "is an alternative.")
        advice.append(f"THE ROOM CHANGED BETWEEN THE SWEEPS at {where} — the repetitions do not "
                      f"match well there (see 'Checking how similar the repetitions are' above). "
                      f"Usual causes: air movement from ventilation, heating or open windows, a "
                      f"temperature change, or people moving in the room. " + what)

    _print_advice(advice)
    return advice


def _print_advice(advice: list) -> None:
    print(f"\n{'═'*74}")
    print("  WHAT TO DO NEXT   (suggestions — you decide what to change)")
    print(f"{'═'*74}")
    if not advice:
        print("  ✅ The measurement looks good — no changes needed. Continue with the next position.")
    for i, item in enumerate(advice, 1):
        head, *options = item.split("\n")
        print(textwrap.fill(head, width=74, initial_indent=f"  {i}. ", subsequent_indent="     "))
        for opt in options:
            print(textwrap.fill(opt, width=74, initial_indent="       ", subsequent_indent="          "))
    print(f"{'═'*74}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  4. Combined check — all channels at once
# ══════════════════════════════════════════════════════════════════════════════

def check_all(
    recording:  np.ndarray,
    rirs:       list,
    mic_names:  list,
    sweep:      np.ndarray,
    fs:         int,
    t_sweep:    float,
    t_idle:     float,
    plot:       bool = True,
) -> list:
    """
    Run check_recording() and check_rir() on every channel and print a
    compact summary table at the end.

    Parameters
    ----------
    recording  : (n_samples, n_channels) array from sd.playrec()
    rirs       : list of 1-D RIR arrays, one per channel
    mic_names  : list of mic name strings, e.g. ['A','B','C','D','E','F']
    sweep      : excitation sweep signal
    fs         : sample rate in Hz
    t_sweep    : sweep duration in seconds
    t_idle     : idle silence in seconds
    plot       : if True, show plots for each channel

    Returns
    -------
    list of dicts, one per channel, each containing:
        'mic', 'recording', 'rir'  (sub-dicts from check_recording/check_rir)
    """
    results = []
    n_ch    = len(mic_names)

    for i, name in enumerate(mic_names):
        rec = recording[:, i] if recording.ndim > 1 else recording
        rir = rirs[i]

        rec_q = check_recording(rec, sweep, fs, t_sweep, t_idle,
                                mic_name=name, plot=plot)
        rir_q = check_rir(rir, fs, mic_name=name, plot=plot)
        results.append({"mic": name, "recording": rec_q, "rir": rir_q})

    _print_summary(results)
    if plot:
        plt.show()
    return results


def check_folder(
    folder:    str,
    sweep:     np.ndarray,
    fs:        int,
    t_sweep:   float,
    t_idle:    float,
    rec_pattern:  str  = "mic_*.wav",
    rir_pattern:  str  = "rir_*.wav",
    plot:      bool = True,
) -> list:
    """
    Load all recordings and RIRs from a folder and run quality checks.

    Looks for files matching rec_pattern in <folder>/recordings/ and
    rir_pattern in <folder>/RIRs/, or falls back to searching folder
    directly if those subfolders don't exist.

    Alternatively pass the folder path directly and it will scan for
    any .wav files, pairing them by name.

    Simplest usage — just give the folder name:

        from lib.measurement_quality import check_folder
        check_folder("Recordings/pos_test_probe", sweep, SAMPLE_RATE, T_SWEEP, T_IDLE)

    Parameters
    ----------
    folder      : path to the folder containing recordings and/or RIRs
    sweep       : excitation sweep signal
    fs          : sample rate in Hz
    t_sweep     : sweep duration in seconds
    t_idle      : idle silence in seconds
    rec_pattern : glob pattern for recording files (default "mic_*.wav")
    rir_pattern : glob pattern for RIR files      (default "rir_*.wav")
    plot        : if True, show plots per channel

    Returns
    -------
    list of result dicts (same format as check_all)
    """
    import soundfile as sf
    from pathlib import Path

    folder = Path(folder)

    # ── find recording and RIR files ─────────────────────────────────────────
    # try standard subfolder layout first
    rec_folder = folder / "Recordings" if (folder / "Recordings").exists() else folder
    rir_folder = folder / "RIRs"       if (folder / "RIRs").exists()       else folder

    rec_files = sorted(rec_folder.glob(rec_pattern))
    rir_files = sorted(rir_folder.glob(rir_pattern))

    # fallback: if no matches, just load all wav files from folder
    if not rec_files and not rir_files:
        all_wavs  = sorted(folder.glob("*.wav"))
        rec_files = [f for f in all_wavs if "rir" not in f.stem.lower()]
        rir_files = [f for f in all_wavs if "rir"     in f.stem.lower()]

    if not rec_files and not rir_files:
        print(f"No WAV files found in {folder}")
        return []

    print(f"Found {len(rec_files)} recording(s) and {len(rir_files)} RIR(s) in {folder}")

    results = []

    # ── process RIRs (always present) ────────────────────────────────────────
    for rir_path in rir_files:
        name = rir_path.stem   # use filename as label
        rir, rir_fs = sf.read(str(rir_path), dtype="float64")
        if rir.ndim > 1:
            rir = rir[:, 0]
        if rir_fs != fs:
            warnings.warn(f"{rir_path.name}: fs={rir_fs}, expected {fs}")

        rir_q = check_rir(rir, rir_fs, mic_name=name, plot=plot)

        # try to find a matching recording file (same mic letter/index)
        rec_q = None
        for rec_path in rec_files:
            if _stem_matches(rir_path.stem, rec_path.stem):
                rec, rec_fs = sf.read(str(rec_path), dtype="float64")
                if rec.ndim > 1:
                    rec = rec[:, 0]
                rec_q = check_recording(rec, sweep, rec_fs, t_sweep, t_idle,
                                        mic_name=name, plot=plot)
                break

        results.append({"mic": name, "recording": rec_q, "rir": rir_q})

    # ── process recordings with no matching RIR ───────────────────────────────
    rir_stems = {r.stem for r in rir_files}
    for rec_path in rec_files:
        if not any(_stem_matches(r, rec_path.stem) for r in rir_stems):
            name = rec_path.stem
            rec, rec_fs = sf.read(str(rec_path), dtype="float64")
            if rec.ndim > 1:
                rec = rec[:, 0]
            rec_q = check_recording(rec, sweep, rec_fs, t_sweep, t_idle,
                                    mic_name=name, plot=plot)
            results.append({"mic": name, "recording": rec_q, "rir": None})

    _print_summary(results)
    if plot:
        plt.show()
    return results


def _stem_matches(rir_stem: str, rec_stem: str) -> bool:
    """Heuristic: two filenames 'match' if they share a common mic letter."""
    for ch in "ABCDEF":
        if ch in rir_stem.upper() and ch in rec_stem.upper():
            return True
    return False
