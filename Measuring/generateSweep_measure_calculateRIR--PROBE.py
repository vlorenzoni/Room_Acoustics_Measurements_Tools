import sounddevice as sd
import soundfile as sf
import numpy as np
import io
import contextlib
from pathlib import Path
import datetime
from lib import sweeps_methods as swp
from lib import repetitions as reps
from lib.acoustics import energy_decay_curve
import matplotlib.pyplot as plt
from lib.measurement_quality import (check_recording, check_rir, recommend_actions,
                                     PNR_GOOD_DB, NOISE_TAIL_S, PEAK_GOOD_DBFS, PEAK_WARN_DBFS)

# ---------------------------------------------------------------------------
# 6-MIC PROBE — one sweep, or several sweeps averaged (N_REPETITIONS)
# All six mics record the same sweeps at once. When averaging, a repetition
# disturbed on any mic is dropped for all mics, so every mic averages the
# same repetitions.
# ---------------------------------------------------------------------------
#   Typical reverberation times (RT60), to choose T_SWEEP and T_IDLE:
#     Anechoic / treated studio   : 0.1 – 0.3 s
#     Office / living room        : 0.3 – 0.8 s
#     Classroom / meeting room    : 0.8 – 1.5 s
#     Large hall / gymnasium      : 1.5 – 3.0 s
#     Church / cathedral          : 3.0 – 8.0 s

N_REPETITIONS = 1                   # 1 = single sweep; 3–8 = average that many sweeps.
                                    # Averaging gains 10*log10(N) dB: 4 → +6 dB, 5 → +7 dB, 8 → +9 dB.
                                    # With N > 1 one extra warm-up sweep is played and discarded,
                                    # and disturbed repetitions (door, footsteps) are rejected.
T_SWEEP = 15                        # sec - sweep length (whole seconds). Longer = less noise:
                                    #       doubling gives +3 dB. Suggested: single sweep 3–4 × RT60,
                                    #       when averaging 2 × RT60 is enough; at least 3 s.
T_IDLE  = 5                         # sec - silence after each sweep (whole seconds): at least RT60 + 1 s.
                                    #       The last second of the RIR is used to measure the noise,
                                    #       so the room must be silent by then.

SAMPLE_RATE = 48000                 # Hz   - must match your audio interface
F_START     = 20                    # Hz   - practical lower limit for speakers
F_FINAL     = 22000                 # Hz   - slightly below Nyquist to avoid ADC filter ringing
VOLUME      = 0.89                  # gain - ~-1 dBFS, leaves headroom to avoid clipping

# ENTER POSITION
position = "test_prob_with_lourdes"  # used for folder naming when saving recordings and RIRs

# PROBE MICROPHONES
mic_names     = ['A', 'B', 'C', 'D', 'E', 'F']
input_mapping = list(range(31, 37))  # RME 12Mic card slots 1-6 (under the UFX+), adjust if needed

# SPECIFY OFFSET
OFFSET = 9311                       # samples - measured with calibration.py (short-circuit the system);
                                    # only applied with causality=True

device_id_or_name = "Fireface UFX+"
base_folder = Path(__file__).parent.parent
n_mics      = len(mic_names)

# ---------------------------------------------------------------------------
# Generate the sweep and the playback stream
# ---------------------------------------------------------------------------
sweep, inverse_sweep = swp.ess_gen_farina(
        F_START, F_FINAL, T_SWEEP, T_IDLE, SAMPLE_RATE,
        fade_in=128, cut_zerocross=True, sweep_gain=VOLUME
    )
period_len = len(sweep)                               # samples per sweep + silence
sweep_len  = period_len - int(T_IDLE * SAMPLE_RATE)   # cut_zerocross may shorten the sweep slightly

playback = reps.make_playback(sweep, sweep_len, N_REPETITIONS)
print(f"Probe: {n_mics} microphones {', '.join(mic_names)} (input channels {input_mapping[0]}–{input_mapping[-1]})")
reps.print_settings(N_REPETITIONS, T_SWEEP, T_IDLE, len(playback) / SAMPLE_RATE)

# ---------------------------------------------------------------------------
# Play and record all six mics in one continuous stream
# ---------------------------------------------------------------------------
print("Available audio devices:")
print(sd.query_devices())
print(f"Using device: {device_id_or_name}")

recording = sd.playrec(
    playback,
    samplerate=SAMPLE_RATE,
    input_mapping=input_mapping,
    output_mapping=[1],
    device=device_id_or_name
)
sd.wait()
recording = np.asarray(recording).reshape(len(recording), -1)      # (samples, mics)

# ---------------------------------------------------------------------------
# Repetitions: reject the disturbed ones, average the raw recordings per mic
# ---------------------------------------------------------------------------
slices = reps.split_repetitions(recording, period_len, N_REPETITIONS)
if N_REPETITIONS > 1:
    good, log, idle_peak_db = reps.reject_disturbed(slices, sweep_len, SAMPLE_RATE, mic_names)
    reps.print_rejections(log, len(good), multi_mic=True)
else:
    good, log, idle_peak_db = [0], [], None
n_good     = len(good)
n_rejected = len(slices) - n_good

# Average raw recordings first, THEN deconvolve once per mic — never average RIRs
averaged = np.mean([slices[i] for i in good], axis=0)                 # (period_len, mics)

# ---------------------------------------------------------------------------
# Deconvolve and save (avgN in the name = N repetitions averaged)
# ---------------------------------------------------------------------------
tag       = f"avg{n_good}_" if N_REPETITIONS > 1 else ""
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
recording_folder = base_folder / "Recordings" / f"pos_{position}"
rir_folder       = base_folder / "RIRs" / f"pos_{position}"
recording_folder.mkdir(parents=True, exist_ok=True)
rir_folder.mkdir(parents=True, exist_ok=True)

rirs = []
for k, name in enumerate(mic_names):
    sf.write(recording_folder / f"mic_{name}_{tag}{timestamp}.wav",
             averaged[:, k].astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
    rir = swp.ess_parse_farina(
        averaged[:, k], inverse_sweep, T_SWEEP, T_IDLE, SAMPLE_RATE, offset=OFFSET, causality=True
    )
    rirs.append(rir)
    sf.write(rir_folder / f"rir_mic_{name}_{tag}{timestamp}.wav",
             rir.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")  # FLOAT: RIR peak can exceed 1.0
print(f"Saved {n_mics} recordings to {recording_folder}")
print(f"Saved {n_mics} RIRs to {rir_folder}  (rir_mic_<A-F>_{tag}{timestamp}.wav)")

# ---------------------------------------------------------------------------
# Quality checks per mic. The full report is printed only for mics with a
# problem; all mics appear in the summary table.
# ---------------------------------------------------------------------------
# Level check on the recording without the rejected repetitions, so a rejected
# door slam does not count as the "loudest moment"
checked = recording if N_REPETITIONS == 1 else np.concatenate([recording[:period_len]] + [slices[i] for i in good])
rir_label = f" (average of {n_good})" if N_REPETITIONS > 1 else ""

results, reports = [], {}
for k, name in enumerate(mic_names):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rec_q = check_recording(checked[:, k], sweep, SAMPLE_RATE, T_SWEEP, T_IDLE, mic_name=name, plot=False)
        rir_q = check_rir(rirs[k], SAMPLE_RATE, mic_name=name + rir_label, plot=False)
    reports[name] = buf.getvalue()
    results.append({"mic": f"mic {name}", "recording": rec_q, "rir": rir_q})

problem = [name for name, r in zip(mic_names, results)
           if not (r["recording"]["passed"] and r["rir"]["passed"]) or r["rir"]["truncated"]
           or not PEAK_WARN_DBFS <= r["recording"]["peak_db"] <= PEAK_GOOD_DBFS]
# full plots for the problem mics, and always for the mic with the lowest band PNR
# (the advice refers to its 'Decay curves per octave band' plot)
worst_mic = min(mic_names, key=lambda n: min(results[mic_names.index(n)]["rir"]["band_pnr_db"].values()))
plot_mics = problem + ([worst_mic] if worst_mic not in problem else [])

for name in problem:
    print(reports[name], end="")

print(f"\n{'═'*74}")
print(f"  ALL PROBE MICS — summary" + (f"   (average of {n_good} repetitions)" if N_REPETITIONS > 1 else ""))
print(f"{'═'*74}")
print(f"  {'Mic':<5}{'Loudest':>10}{'SNR':>8}{'PNR':>8}   {'Lowest band PNR':<18}{'Died out':<10}Result")
print(f"  {'':<5}{'(dBFS)':>10}{'(dB)':>8}{'(dB)':>8}")
print(f"  {'─'*70}")
for name, r in zip(mic_names, results):
    rq, iq = r["recording"], r["rir"]
    fc, low_pnr = min(iq["band_pnr_db"].items(), key=lambda kv: kv[1])
    band = f"{low_pnr:.0f} dB @ {fc} Hz" + (" ⚠️" if low_pnr < PNR_GOOD_DB else "")
    ok   = "⚠️  see report above" if name in problem else "✅ OK"
    print(f"  {name:<5}{rq['peak_db']:>10.1f}{rq['snr_db']:>8.1f}{iq['pnr_db']:>8.1f}   "
          f"{band:<18}{'yes' if not iq['truncated'] else 'NO ⚠️':<10}{ok}")
print(f"  {'─'*70}")
print("  SNR = signal-to-noise ratio of the recording (aim for 50 dB or more)")
print("  PNR = peak-to-noise ratio of the RIR (T30 needs 45 dB, T20 needs 35 dB)")
print(f"  Plots: 'All probe mics — decay curves' for all six mics side by side; "
      f"full plots for mic {', '.join(plot_mics)}")
print(f"{'═'*74}")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
# Per-repetition spectrograms, for the mic with the strongest disturbance
if N_REPETITIONS > 1:
    spec_mic = int(np.argmax(idle_peak_db.max(axis=0))) if n_rejected else 0
    reps.plot_repetition_spectrograms(slices, log, sweep_len, SAMPLE_RATE, spec_mic, f"mic {mic_names[spec_mic]}")

# All six RIRs side by side — level in dB with the decay curve on top
fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey=True, constrained_layout=True)
for ax, name, rir, r in zip(axes.flat, mic_names, rirs, results):
    t     = np.arange(len(rir)) / SAMPLE_RATE
    level = 20 * np.log10(np.abs(rir) / (np.max(np.abs(rir)) + 1e-30) + 1e-12)
    onset = int(np.argmax(np.abs(rir)))
    edc, _, _ = energy_decay_curve(rir[onset:], SAMPLE_RATE)
    ax.plot(t, level, color="#90CAF9", lw=0.4, label="RIR level")
    ax.plot(t[onset:onset + len(edc)], edc, color="#1B5E20", lw=1.5, label="Decay curve")
    noise_len = min(int(NOISE_TAIL_S * SAMPLE_RATE), len(rir) // 2)
    ax.axvspan(t[-1] - noise_len / SAMPLE_RATE, t[-1], color="#888", alpha=0.2, label="Noise area")
    pnr = r["rir"]["pnr_db"]
    ax.set_title(f"mic {name} — PNR {pnr:.0f} dB", color="black" if pnr >= PNR_GOOD_DB else "red")
    ax.set_ylim(-90, 5)
    ax.grid(True, alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel("Time (s)")
for ax in axes[:, 0]:
    ax.set_ylabel("Level (dB)")
axes.flat[0].legend(fontsize=8, loc="upper right")
fig.suptitle("All probe mics — decay curves" + (f" (average of {n_good} repetitions)" if N_REPETITIONS > 1 else "")
             + f"  |  red title = PNR below {PNR_GOOD_DB} dB", fontsize=12)

# Full plot set (RIR, spectrogram, decay curves per band) for the problem mics and the
# mic with the lowest band PNR
for name in plot_mics:
    with contextlib.redirect_stdout(io.StringIO()):
        check_rir(rirs[mic_names.index(name)], SAMPLE_RATE, mic_name=name + rir_label, plot=True)

# ---------------------------------------------------------------------------
# Advice for the next measurement (printed before the plot windows open)
# ---------------------------------------------------------------------------
recommend_actions(results, T_SWEEP, T_IDLE, n_repetitions=N_REPETITIONS, n_rejected=n_rejected)
plt.show()
