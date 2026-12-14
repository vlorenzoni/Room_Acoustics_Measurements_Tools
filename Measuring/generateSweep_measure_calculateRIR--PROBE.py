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
# 6-MIC PROBE — one sweep, or several sweeps (N_REPETITIONS, REPETITION_MODE)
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
REPETITION_MODE = "average"         # only used when N_REPETITIONS > 1:
                                    #   "average" = average the good repetitions (less noise, see above)
                                    #   "best"    = keep only one repetition (as Hannes Rosseel did): no
                                    #               noise gain, but not affected by changes in the room
                                    #               between sweeps. The plot 'Per-repetition spectrograms'
                                    #               opens with each sweep's PNR: click the one to keep
                                    #               (or press its number key; Enter = suggested, highest
                                    #               PNR). Typing the number in the terminal also works.
                                    #               Only that one is turned into the RIR and saved.
                                    # Either way the script checks how similar the repetitions are and
                                    # warns when the room changed (then averaging can shorten T20/T30).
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
FADE_IN     = 0.05                  # sec  - Hann fade at the start and end of the sweep, as in Hannes
FADE_OUT    = 0.0125                #        Rosseel's chapel measurements (wlen_start = 19200 and
                                    #        wlen_end = 4800 samples at 192 kHz, half a window per end)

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
        fade_in=int(FADE_IN * SAMPLE_RATE), fade_out=int(FADE_OUT * SAMPLE_RATE),
        sweep_gain=VOLUME
    )
period_len = len(sweep)                               # samples per sweep + silence
sweep_len  = period_len - int(T_IDLE * SAMPLE_RATE)   # samples of sweep (the rest is silence)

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
# Repetitions: reject the disturbed ones, check how similar the others are,
# then average the raw recordings per mic (or keep the one you choose)
# ---------------------------------------------------------------------------
reps.check_mode(REPETITION_MODE)
def deconvolve(x):
    return swp.ess_parse_farina(x, inverse_sweep, T_SWEEP, T_IDLE, SAMPLE_RATE, offset=OFFSET, causality=True)

slices = reps.split_repetitions(recording, period_len, N_REPETITIONS, REPETITION_MODE)
similarity, kept = None, None
if N_REPETITIONS > 1:
    good, log, idle_peak_db = reps.reject_disturbed(slices, sweep_len, SAMPLE_RATE, mic_names)
    reps.print_rejections(log, len(good), multi_mic=True, mode=REPETITION_MODE)
    similarity = reps.compare_repetitions(slices, good, deconvolve, SAMPLE_RATE, mic_names)
    reps.print_similarity(similarity, REPETITION_MODE, multi_mic=True)
    # Per-repetition spectrograms of the recorded sweeps, with the PNR of each repetition
    rep_plot = reps.plot_repetition_spectrograms(slices, log, sweep_len, SAMPLE_RATE, [f"mic {n}" for n in mic_names],
                                                 similarity, REPETITION_MODE)
    if REPETITION_MODE == "best":             # you choose in the plot or terminal; Enter = suggestion
        kept = reps.choose_repetition(similarity, log, rep_plot)   # the same repetition for all mics
else:
    good, log, idle_peak_db = [0], [], None
n_good     = len(good)
n_rejected = len(slices) - n_good

if kept is not None:          # "best": only the chosen repetition
    averaged = slices[kept]                                           # (period_len, mics)
else:                         # average raw recordings first, THEN deconvolve once per mic — never average RIRs
    averaged = np.mean([slices[i] for i in good], axis=0)             # (period_len, mics)

# avgN = N repetitions averaged, best_repN = only repetition N kept
if N_REPETITIONS == 1:
    tag, used = "", ""
elif kept is not None:
    tag, used = f"best_rep{kept + 1}_", f" (repetition {kept + 1}, " + ("highest PNR)" if kept == similarity["best"] else "your choice)")
else:
    tag, used = f"avg{n_good}_", f" (average of {n_good} repetitions)"

# ---------------------------------------------------------------------------
# Deconvolve and save
# ---------------------------------------------------------------------------
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
recording_folder = base_folder / "Recordings" / f"pos_{position}"
rir_folder       = base_folder / "RIRs" / f"pos_{position}"
recording_folder.mkdir(parents=True, exist_ok=True)
rir_folder.mkdir(parents=True, exist_ok=True)

rirs = []
for k, name in enumerate(mic_names):
    sf.write(recording_folder / f"mic_{name}_{tag}{timestamp}.wav",
             averaged[:, k].astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
    rir = deconvolve(averaged[:, k])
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
rir_label = used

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
# A mic gets its own full plot set only when it has a problem (above). An octave band
# too noisy for T30 is usually the same on all mics (speaker, room), so only the worst
# of those mics gets its own plots: the advice refers to its 'Decay curves per octave band'.
low_pnr   = {name: min(r["rir"]["band_pnr_db"].values()) for name, r in zip(mic_names, results)}
worst_mic = min(low_pnr, key=low_pnr.get)
plot_mics = problem + ([worst_mic] if low_pnr[worst_mic] < PNR_GOOD_DB and worst_mic not in problem else [])

for name in problem:
    print(reports[name], end="")

print(f"\n{'═'*74}")
print(f"  ALL PROBE MICS — summary" + ("  " + used if used else ""))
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
print("  Plots: 'All probe mics — recorded sweeps', '... — spectrograms of the RIRs' and")
print("         '... — decay curves' show all six mics")
own = ([f"mic {n} (see its report above)" for n in problem]
       + [f"mic {n} (noisiest band)" for n in plot_mics if n not in problem])
print("         side by side" + (f"; own full plots for {', '.join(own)}" if own else "; no mic needs its own plots"))
print(f"{'═'*74}")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
# All six recorded sweeps side by side (the recording that was deconvolved: the
# average of the good repetitions, or the kept one, when N_REPETITIONS > 1). A clean sweep is one bright
# rising curve; hum, clicks or a mic that recorded nothing show up here first.
fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey=True, constrained_layout=True)
for ax, name, k in zip(axes.flat, mic_names, range(n_mics)):
    spec, _, _, im = ax.specgram(averaged[:, k], Fs=SAMPLE_RATE, NFFT=1024, noverlap=512, cmap="inferno")
    top = 10 * np.log10(spec.max() + 1e-30)
    im.set_clim(top - 100, top)
    ax.axvline(sweep_len / SAMPLE_RATE, color="white", ls="--", lw=0.8)
    ax.set_title(f"mic {name}" + (" — see its own plots" if name in problem else ""),
                 color="red" if name in problem else "black")
for ax in axes[1]:
    ax.set_xlabel("Time (s)")
for ax in axes[:, 0]:
    ax.set_ylabel("Frequency (Hz)")
fig.colorbar(im, ax=axes, label="dB (each mic scaled to its own loudest point; bar shown for mic F)", shrink=0.8)
fig.suptitle("All probe mics — recorded sweeps" + used
             + "  |  dashed line = end of the sweep", fontsize=12)

# All six RIR spectrograms side by side — for noise artefacts: horizontal lines = hum
# or fans, vertical stripes = clicks, bangs or doors. Each mic is scaled to its own
# loudest point (0 dB), so artefacts show up on a quiet mic too.
fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey=True, constrained_layout=True)
for ax, name, rir in zip(axes.flat, mic_names, rirs):
    spec, _, _, im = ax.specgram(rir, Fs=SAMPLE_RATE, NFFT=1024, noverlap=768, cmap="inferno")
    top = 10 * np.log10(spec.max() + 1e-30)
    im.set_clim(top - 90, top)
    ax.set_title(f"mic {name}" + (" — see its own plots" if name in plot_mics else ""),
                 color="red" if name in plot_mics else "black")
for ax in axes[1]:
    ax.set_xlabel("Time (s)")
for ax in axes[:, 0]:
    ax.set_ylabel("Frequency (Hz)")
fig.colorbar(im, ax=axes, label="dB (each mic scaled to its own loudest point; bar shown for mic F)", shrink=0.8)
fig.suptitle("All probe mics — spectrograms of the RIRs  |  horizontal lines = hum or fans, "
             "vertical stripes = clicks, bangs or doors", fontsize=12)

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
fig.suptitle("All probe mics — decay curves" + used
             + f"  |  red title = PNR below {PNR_GOOD_DB} dB", fontsize=12)

# Full plot sets for each mic with a problem: the recording (waveform, envelope,
# spectrogram) and the RIR (RIR, spectrogram, decay curves per band). The mic with the
# noisiest band, when it has no other problem, gets only the RIR plots.
for name in plot_mics:
    k = mic_names.index(name)
    with contextlib.redirect_stdout(io.StringIO()):
        if name in problem:
            check_recording(checked[:, k], sweep, SAMPLE_RATE, T_SWEEP, T_IDLE, mic_name=name, plot=True)
        check_rir(rirs[k], SAMPLE_RATE, mic_name=name + rir_label, plot=True)

# ---------------------------------------------------------------------------
# Advice for the next measurement (printed before the plot windows open)
# ---------------------------------------------------------------------------
recommend_actions(results, T_SWEEP, T_IDLE, n_repetitions=N_REPETITIONS, n_rejected=n_rejected,
                  repetition_mode=REPETITION_MODE,
                  unstable_bands=similarity["unstable"] if similarity else None)
plt.show()
