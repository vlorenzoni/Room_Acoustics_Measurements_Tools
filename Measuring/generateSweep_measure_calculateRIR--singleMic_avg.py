import sounddevice as sd
import soundfile as sf
import numpy as np
import math
from pathlib import Path
import datetime
from lib import sweeps_methods as swp
import matplotlib.pyplot as plt
from lib.measurement_quality import check_recording, check_rir, recommend_actions

# ---------------------------------------------------------------------------
# ROOM & MEASUREMENT PARAMETERS
# ---------------------------------------------------------------------------
#   Typical values:
#     Anechoic / treated studio   : 0.1 – 0.3 s
#     Office / living room        : 0.3 – 0.8 s
#     Classroom / meeting room    : 0.8 – 1.5 s
#     Large hall / gymnasium      : 1.5 – 3.0 s
#     Church / cathedral          : 3.0 – 8.0 s
#

RT60_ESTIMATE = 1.0                 # sec - adjust before every session, sweep parameters depend on this.

#   T_SWEEP rule : when averaging, T_sweep >= 2 * RT60 is sufficient —
#                  SNR is split between sweep length and number of averages.
#                  (Single-sweep rule would be 6 * RT60, but that is wasteful here.)
#                  Floor at 3 s (minimum useful sweep length).
#
#   T_IDLE rule  : T_idle >= RT60 + 1 s (full tail capture + safety margin)
#                  floor at 3 s (minimum to avoid tail wrap-around in deconvolution)
#
#   Both are derived from the same RT60_ESTIMATE so they are always
#   internally consistent. Never set them independently.
#   math.ceil ensures integer seconds are always passed to ess_gen_farina.
#
#   Total measurement time = (N_AVERAGES + 1) * (T_SWEEP + T_IDLE)
#   e.g. RT60=1.0 s → T_SWEEP=3 s, T_IDLE=3 s, N=5 → 6 * 6 = 36 s

T_SWEEP = math.ceil(max(2.0 * RT60_ESTIMATE, 3.0))   # sec — ceil: always rounds up, safe for ess_gen_farina
T_IDLE  = math.ceil(max(RT60_ESTIMATE + 1.0, 3.0))   # sec — ceil: never shorter than intended

SAMPLE_RATE = 48000                 # Hz   - must match your audio interface
F_START     = 20                    # Hz   - practical lower limit for speakers
F_FINAL     = 22000                 # Hz   - slightly below Nyquist to avoid ADC filter ringing
VOLUME      = 0.89                  # gain - ~-1 dBFS, leaves headroom to avoid clipping

N_AVERAGES           = 5            # number of USEFUL repetitions to average.
                                    # Total sweeps played = N_AVERAGES + 1 (the +1 is a mandatory
                                    # latency-absorbing sweep that is always discarded).
                                    # So N_AVERAGES=5 → 6 sweeps played, 5 averaged.
                                    # SNR gain = 10*log10(N):
                                    #   4  →  +6.0 dB
                                    #   5  →  +7.0 dB
                                    #   8  →  +9.0 dB
                                    #   16 → +12.0 dB
                                    # Increase in noisy/non-stationary environments.
MIN_CLEAN            = 3            # minimum clean sweeps required after rejection —
                                    # raises RuntimeError if fewer survive, forcing you
                                    # to fix the noise source or increase N_AVERAGES.
OUTLIER_THRESHOLD_DB = 2.0          # dB  - global: repetitions whose total energy deviates
                                    #       more than this from the median are discarded.
                                    #       Tighter than 3 dB because noise during the sweep
                                    #       smears across the entire RIR after deconvolution.
                                    #       This is the primary defence against sweep contamination.
LOCAL_TRANSIENT_DB   = 10.0         # dB  - local: a window of the IDLE portion is flagged when its
                                    #       energy exceeds the same window in the other repetitions
                                    #       (their median) by more than this. The end of the sweep
                                    #       (shifted into the idle by the system latency) and the
                                    #       reverberant decay repeat identically in every repetition,
                                    #       so only one-off events (door slam, footstep) stand out.
                                    #       Comparing against the median of the same slice instead
                                    #       would flag that decay on every clean sweep at good SNR.
                                    #       Idle transients only corrupt the RIR tail; direct sound
                                    #       and early reflections are unaffected.
LOCAL_WINDOW_SEC     = 0.5          # sec - sliding window length for local transient check.
IDLE_NOISE_LEVEL     = 1e-5         # gain - noise injected into idle silence (-100 dBFS) to prevent
                                    #        DAC relay clicks on the RME Fireface (and similar interfaces)
                                    #        that activate a mute relay after ~1-2 s of silence.
                                    #        Level is well below the microphone noise floor and has
                                    #        negligible effect on the RIR noise floor after deconvolution.
                                    #        Set to 0.0 to disable if your interface does not have this issue.


# ENTER POSITION
position = "test_1mic_avg"    # Name of the position, used for folder naming when saving recordings and RIRs.

# SPECIFY MICROPHONE CHANNEL
mic_channel = 9  # Microphone channel number from soundcard or from totalmix.

# SPECIFY OFFSET
OFFSET = 9309                       # samples - measured integer from calibration, applied to correct
                                    # system latency. Only applied when causality=True. Use Calibration.py to measure.


base_folder = Path(__file__).parent.parent

# ---------------------------------------------------------------------------
# Generate the sweep signal (single period)
# ---------------------------------------------------------------------------
sweep, inverse_sweep = swp.ess_gen_farina(
        F_START, F_FINAL, T_SWEEP, T_IDLE, SAMPLE_RATE,
        fade_in=128, cut_zerocross=True, sweep_gain=VOLUME
    )

period_len = len(sweep)                         # samples per sweep+idle period
# Derive sweep_len from period_len and T_IDLE rather than from T_SWEEP directly.
# ess_gen_farina with cut_zerocross=True may produce a sweep slightly shorter
# than T_SWEEP * SAMPLE_RATE, so computing from the other end is exact.
idle_len   = int(T_IDLE * SAMPLE_RATE)          # silence samples — T_IDLE is an integer, exact
sweep_len  = period_len - idle_len              # actual sweep samples as generated

# ---------------------------------------------------------------------------
# Playback: (N_AVERAGES + 1) repetitions in one continuous stream.
# Sweep 0 is discarded — it absorbs the audio interface I/O latency so that
# all N_AVERAGES useful slices are sample-accurately aligned to each other.
# Total sweeps played = N_AVERAGES + 1 = 6 (5 useful + 1 latency absorber).
# ---------------------------------------------------------------------------
# Build playback explicitly rather than np.tile so we can inject idle noise.
# Idle noise (-100 dBFS) prevents DAC relay clicks on interfaces (e.g. RME Fireface)
# that activate a mute/protection relay after ~1-2 s of silence.
n_periods = N_AVERAGES + 1
playback  = np.zeros(n_periods * period_len)
for _i in range(n_periods):
    playback[_i * period_len : (_i + 1) * period_len] = sweep

if IDLE_NOISE_LEVEL > 0:
    rng = np.random.default_rng(seed=0)   # fixed seed: reproducible, not correlated sweep-to-sweep
    for _i in range(n_periods):
        idle_start = _i * period_len + sweep_len
        idle_end   = (_i + 1) * period_len
        playback[idle_start:idle_end] += IDLE_NOISE_LEVEL * rng.standard_normal(idle_end - idle_start)

total_sec = n_periods * period_len / SAMPLE_RATE
print("Measurement settings:")
print(f"  Each sweep lasts {T_SWEEP} s, followed by {T_IDLE} s of silence (T_SWEEP, T_IDLE)")
print(f"  {N_AVERAGES + 1} sweeps are played: the first only warms up the audio interface,")
print(f"  the other {N_AVERAGES} are averaged (N_AVERAGES)")
print(f"  Total duration: {total_sec:.0f} s — keep the room quiet until it is finished")

# ---------------------------------------------------------------------------
# Audio device setup
# ---------------------------------------------------------------------------
print("Available audio devices:")
print(sd.query_devices())

device_id_or_name = "Fireface UFX+"
print(f"Using device: {device_id_or_name}")

# ---------------------------------------------------------------------------
# Single continuous recording (never stop the stream between repetitions —
# this is what guarantees sample-accurate alignment across all slices)
# ---------------------------------------------------------------------------
recording_raw = sd.playrec(
    playback,
    samplerate=SAMPLE_RATE,
    input_mapping=mic_channel,
    output_mapping=[1],
    device=device_id_or_name
)
sd.wait()

recording_raw = recording_raw.flatten()

# ---------------------------------------------------------------------------
# Slice into N_AVERAGES periods, discarding sweep 0 (latency absorber).
# Each slice layout is exactly [sweep | idle] as expected by ess_parse_farina.
# ---------------------------------------------------------------------------
slices = []
for i in range(1, N_AVERAGES + 1):              # i=0 is the latency absorber, skip it
    start = i * period_len
    chunk = recording_raw[start : start + period_len]
    if len(chunk) < period_len:                 # guard: recording ended early (OS scheduling)
        print(f"  ⚠️  Repetition {i} was cut short (the recording ended early) — not used.")
        continue
    slices.append(chunk)

if len(slices) < MIN_CLEAN:
    raise RuntimeError(
        f"Only {len(slices)} complete repetition(s) were recorded instead of {N_AVERAGES}: "
        f"the recording ended early. Run the measurement again."
    )

# ---------------------------------------------------------------------------
# Two-stage outlier rejection
#   Stage 1 — global energy of the full period:
#              catches broadly contaminated sweeps (sustained HVAC, loud noise).
#              Threshold is tight (2 dB) because sweep contamination smears
#              across the entire RIR after deconvolution.
#
#   Stage 2 — sliding windows on the IDLE portion, each compared with the
#              same window in the other repetitions (median across slices):
#              catches short transients (door slam, footstep) that do not move
#              global energy enough for Stage 1. Everything that repeats in
#              every slice (sweep end shifted by latency, reverberant decay)
#              cancels out of the comparison.
#              Idle transients only corrupt the RIR tail, not direct sound.
# ---------------------------------------------------------------------------
window_len = int(LOCAL_WINDOW_SEC * SAMPLE_RATE)
energies   = np.array([np.sum(s ** 2) for s in slices])
median_e   = np.median(energies)

idle_window_starts = range(0, idle_len - window_len + 1, window_len // 2)
idle_energies = np.array([
    [np.sum(s[sweep_len + j : sweep_len + j + window_len] ** 2) for j in idle_window_starts]
    for s in slices
])
idle_reference = np.median(idle_energies, axis=0)   # per-window energy of a typical repetition

clean_slices  = []
rejection_log = []          # one entry per sweep, for the diagnostic plots

for i, (s, e) in enumerate(zip(slices, energies)):
    global_dev_db = 10 * np.log10(e / median_e)

    # Stage 1: global energy — primary defence for sweep contamination
    if abs(global_dev_db) >= OUTLIER_THRESHOLD_DB:
        rejection_log.append((i + 1, global_dev_db,
                              "REJECTED ❌ — louder or quieter than the others (noise during the sweep?)"))
        continue

    # Stage 2: transient in IDLE portion, relative to the other repetitions
    idle_peak_db = float(np.max(10 * np.log10((idle_energies[i] + 1e-30) / (idle_reference + 1e-30))))
    if idle_peak_db > LOCAL_TRANSIENT_DB:
        rejection_log.append((i + 1, global_dev_db,
                              f"REJECTED ❌ — a short noise in the silence after the sweep, "
                              f"{idle_peak_db:.0f} dB louder than in the others (door, footstep?)"))
        continue

    clean_slices.append(s)
    rejection_log.append((i + 1, global_dev_db, "OK ✅"))

print("\nChecking each repetition for disturbances:")
print(f"  (total loudness compared with the typical repetition; more than ±{OUTLIER_THRESHOLD_DB:.0f} dB = rejected)")
for sweep_n, dev, status in rejection_log:
    print(f"  Repetition {sweep_n}: {dev:+5.2f} dB  {status}")

n_rejected = len(slices) - len(clean_slices)
if n_rejected > 0:
    print(f"  ⚠️  {n_rejected} of the {len(slices)} repetitions {'was' if n_rejected == 1 else 'were'} rejected.")
    print("      Look at the plot 'Per-repetition spectrograms' (red title = rejected) to see the disturbance.")
print(f"  The {len(clean_slices)} good repetitions are averaged.\n")

if len(clean_slices) < MIN_CLEAN:
    raise RuntimeError(
        f"Only {len(clean_slices)} good repetition(s) left, at least {MIN_CLEAN} are needed. "
        f"The room was too noisy: wait for a quieter moment, remove the noise source, "
        f"or increase N_AVERAGES."
    )

# Average raw recordings, THEN deconvolve once — never average RIRs directly
averaged_recording = np.mean(clean_slices, axis=0)  # clean slices only — used for RIR

# ---------------------------------------------------------------------------
# Save the averaged raw recording
# ---------------------------------------------------------------------------
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
recording_folder = base_folder / "Recordings" / f"pos_{position}"
recording_folder.mkdir(parents=True, exist_ok=True)
recording_file_path = recording_folder / f"recording_avg{len(clean_slices)}_{timestamp}.wav"   # avgN = N repetitions averaged
print(recording_file_path)
sf.write(recording_file_path, averaged_recording, SAMPLE_RATE, subtype="FLOAT")

# ---------------------------------------------------------------------------
# Deconvolve once on the averaged signal
# ---------------------------------------------------------------------------
rir = swp.ess_parse_farina(
    averaged_recording, inverse_sweep, T_SWEEP, T_IDLE, SAMPLE_RATE,
    offset=OFFSET, causality=True
)

rir_folder = base_folder / "RIRs" / f"pos_{position}"
rir_folder.mkdir(parents=True, exist_ok=True)
rir_file_path = rir_folder / f"rir_avg{len(clean_slices)}_{timestamp}.wav"   # avgN = N repetitions averaged
print(rir_file_path)
sf.write(rir_file_path, rir, SAMPLE_RATE, subtype="FLOAT")  # FLOAT: RIR peak can exceed 1.0; default PCM_16 would clip it

# ---------------------------------------------------------------------------
# Diagnostics — Figure 1: per-repetition energy bar chart
# ---------------------------------------------------------------------------
bar_colors = [
    "red" if "REJECTED" in status else "steelblue"
    for _, _, status in rejection_log
]

plt.figure(figsize=(12, 4))
plt.bar(range(1, len(rejection_log) + 1), 10 * np.log10(energies / median_e), color=bar_colors)
plt.axhline(0, color="k", linewidth=0.8)
plt.axhline( OUTLIER_THRESHOLD_DB, color="r", linestyle="--", linewidth=0.8,
             label=f"±{OUTLIER_THRESHOLD_DB} dB global threshold")
plt.axhline(-OUTLIER_THRESHOLD_DB, color="r", linestyle="--", linewidth=0.8)
plt.title("Per-repetition energy deviation from median (red = rejected)")
plt.xlabel("Repetition #")
plt.ylabel("ΔEnergy (dB)")
plt.xticks(range(1, len(rejection_log) + 1))
plt.legend()
plt.grid()
plt.tight_layout()

# ---------------------------------------------------------------------------
# Diagnostics — Figure 2: per-repetition spectrograms
# Each sweep shown individually so noise events are visible before averaging
# hides them. Rejected sweeps have a red title, clean ones green.
# A vertical dashed line marks the sweep/idle boundary in each panel.
# ---------------------------------------------------------------------------
n_slices   = len(slices)
fig, axes  = plt.subplots(n_slices, 1, figsize=(12, 2 * n_slices), sharex=True)
if n_slices == 1:
    axes = [axes]   # ensure iterable when only one slice

sweep_boundary_sec = sweep_len / SAMPLE_RATE

for i, (s, (sweep_n, dev, status)) in enumerate(zip(slices, rejection_log)):
    axes[i].specgram(s, Fs=SAMPLE_RATE, NFFT=1024, noverlap=512)
    axes[i].axvline(sweep_boundary_sec, color="white", linestyle="--",
                    linewidth=0.8, label="sweep/idle boundary")
    title_color = "red" if "REJECTED" in status else "green"
    verdict = "rejected" if "REJECTED" in status else "OK"
    axes[i].set_title(f"Repetition {sweep_n}: {verdict}  (loudness {dev:+.1f} dB vs. typical)",
                      color=title_color, fontsize=9)
    axes[i].set_ylabel("Hz", fontsize=8)

axes[-1].set_xlabel("Time [sec]")
plt.suptitle("Per-repetition spectrograms  |  red title = rejected", fontsize=11, y=1.002)
plt.tight_layout()

# ---------------------------------------------------------------------------
# Diagnostics — Figure 3: estimated RIR
# ---------------------------------------------------------------------------
plt.figure(figsize=(12, 4))
plt.plot(rir)
plt.title("Estimated RIR (averaged)")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude")
plt.xlim(0, len(rir))
plt.grid()
plt.tight_layout()

# ---------------------------------------------------------------------------
# Data quality: input level of the raw recording, then the averaged RIR
# (spectrogram, SNR/PNR with noise from the last second, decay curves per
# octave band), and advice for the next measurement — printed before the
# plot windows open
# ---------------------------------------------------------------------------
mic_label = f"ch{mic_channel}"
rec_q = check_recording(recording_raw, sweep, SAMPLE_RATE, T_SWEEP, T_IDLE, mic_name=mic_label, plot=False)
rir_q = check_rir(rir, SAMPLE_RATE, mic_name=f"{mic_label} (averaged)")
recommend_actions([{"mic": mic_label, "recording": rec_q, "rir": rir_q}], T_SWEEP, T_IDLE,
                  n_averages=N_AVERAGES, n_rejected=n_rejected, script="average")
plt.show()