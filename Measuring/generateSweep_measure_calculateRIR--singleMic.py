import sounddevice as sd
import soundfile as sf
import numpy as np
from pathlib import Path
import datetime
from lib import sweeps_methods as swp
from lib import repetitions as reps
import matplotlib.pyplot as plt
from lib.measurement_quality import check_recording, check_rir, recommend_actions

# ---------------------------------------------------------------------------
# SINGLE MICROPHONE — one sweep, or several sweeps (N_REPETITIONS, REPETITION_MODE)
# ---------------------------------------------------------------------------
#   Typical reverberation times (RT60), to choose T_SWEEP and T_IDLE:
#     Anechoic / treated studio   : 0.1 – 0.3 s
#     Office / living room        : 0.3 – 0.8 s
#     Classroom / meeting room    : 0.8 – 1.5 s
#     Large hall / gymnasium      : 1.5 – 3.0 s
#     Church / cathedral          : 3.0 – 8.0 s

N_REPETITIONS = 3                  # 1 = single sweep; 3–8 = average that many sweeps.
                                    # Averaging gains 10*log10(N) dB: 4 → +6 dB, 5 → +7 dB, 8 → +9 dB.
                                    # With N > 1 one extra warm-up sweep is played and discarded,
                                    # and disturbed repetitions (door, footsteps) are rejected.
REPETITION_MODE = "best"  #average#       # only used when N_REPETITIONS > 1:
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
T_SWEEP = 6                         # sec - sweep length (whole seconds). Longer = less noise:
                                    #       doubling gives +3 dB. Suggested: single sweep 3–4 × RT60,
                                    #       when averaging 2 × RT60 is enough; at least 3 s.
T_IDLE  = 6                         # sec - silence after each sweep (whole seconds): at least RT60 + 1 s.
                                    #       The last second of the RIR is used to measure the noise,
                                    #       so the room must be silent by then.

SAMPLE_RATE = 48000                 # Hz   - must match your audio interface
F_START     = 20                    # Hz   - practical lower limit for speakers
F_FINAL     = 22000                 # Hz   - slightly below Nyquist to avoid ADC filter ringing
VOLUME      = 0.05                  # gain - ~-1 dBFS, leaves headroom to avoid clipping
FADE_IN     = 0.05                  # sec  - Hann fade at the start and end of the sweep, as in Hannes
FADE_OUT    = 0.0125                #        Rosseel's chapel measurements (wlen_start = 19200 and
                                    #        wlen_end = 4800 samples at 192 kHz, half a window per end)

# ENTER POSITION
position = "test_1mic_10-new"   # used for folder naming when saving recordings and RIRs

# SPECIFY MICROPHONE CHANNEL
mic_channel = 9                     # microphone channel number from the soundcard or TotalMix

# SPECIFY OFFSET
OFFSET = 9309                       # samples - measured with calibration.py (short-circuit the system);
                                    # corrects the latency so the direct sound lands at the right time.
                                    # Only applied with causality=True.

device_id_or_name = "Fireface UFX+"
base_folder = Path(__file__).parent.parent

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
reps.print_settings(N_REPETITIONS, T_SWEEP, T_IDLE, len(playback) / SAMPLE_RATE)

# ---------------------------------------------------------------------------
# Play and record (one continuous stream, also when repeating)
# ---------------------------------------------------------------------------
print("Available audio devices:")
print(sd.query_devices())
print(f"Using device: {device_id_or_name}")

recording = sd.playrec(
    playback,
    samplerate=SAMPLE_RATE,
    input_mapping=[mic_channel],
    output_mapping=[1],
    device=device_id_or_name
)
sd.wait()
recording = np.asarray(recording).reshape(len(recording), -1)      # (samples, 1)

# ---------------------------------------------------------------------------
# Repetitions: reject the disturbed ones, check how similar the others are,
# then average the raw recordings (or keep the one you choose)
# ---------------------------------------------------------------------------
reps.check_mode(REPETITION_MODE)
def deconvolve(x):
    return swp.ess_parse_farina(x, inverse_sweep, T_SWEEP, T_IDLE, SAMPLE_RATE, offset=OFFSET, causality=True)

slices    = reps.split_repetitions(recording, period_len, N_REPETITIONS, REPETITION_MODE)
mic_label = f"ch{mic_channel}"
similarity, kept = None, None
if N_REPETITIONS > 1:
    good, log, _ = reps.reject_disturbed(slices, sweep_len, SAMPLE_RATE, [mic_label])
    reps.print_rejections(log, len(good), mode=REPETITION_MODE)
    similarity = reps.compare_repetitions(slices, good, deconvolve, SAMPLE_RATE, [mic_label])
    reps.print_similarity(similarity, REPETITION_MODE)
    # Per-repetition spectrograms of the recorded sweeps, with the PNR of each repetition
    rep_plot = reps.plot_repetition_spectrograms(slices, log, sweep_len, SAMPLE_RATE, [mic_label],
                                                 similarity, REPETITION_MODE)
    if REPETITION_MODE == "best":             # you choose in the plot or terminal; Enter = suggestion
        kept = reps.choose_repetition(similarity, log, rep_plot)
else:
    good, log = [0], []
n_good     = len(good)
n_rejected = len(slices) - n_good

if kept is not None:          # "best": only the chosen repetition
    averaged = slices[kept][:, 0]
else:                         # average raw recordings first, THEN deconvolve once — never average RIRs
    averaged = np.mean([slices[i] for i in good], axis=0)[:, 0]
rir = deconvolve(averaged)

# ---------------------------------------------------------------------------
# Save (avgN = N repetitions averaged, best_repN = only repetition N kept)
# ---------------------------------------------------------------------------
if N_REPETITIONS == 1:
    tag, rir_label = "", ""
elif kept is not None:
    tag, rir_label = f"best_rep{kept + 1}_", f" (repetition {kept + 1}, " + ("highest PNR)" if kept == similarity["best"] else "your choice)")
else:
    tag, rir_label = f"avg{n_good}_", f" (average of {n_good})"
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

recording_folder = base_folder / "Recordings" / f"pos_{position}"
recording_folder.mkdir(parents=True, exist_ok=True)
recording_file_path = recording_folder / f"recording_{tag}{timestamp}.wav"
sf.write(recording_file_path, averaged.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
print(recording_file_path)

rir_folder = base_folder / "RIRs" / f"pos_{position}"
rir_folder.mkdir(parents=True, exist_ok=True)
rir_file_path = rir_folder / f"rir_{tag}{timestamp}.wav"
sf.write(rir_file_path, rir.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")  # FLOAT: RIR peak can exceed 1.0
print(rir_file_path)

# ---------------------------------------------------------------------------
# Quality checks, plots and advice for the next measurement
# (the reports and advice are printed before the plot windows open)
# ---------------------------------------------------------------------------
# Level check on the recording without the rejected repetitions, so a rejected
# door slam does not count as the "loudest moment"
checked = recording if N_REPETITIONS == 1 else np.concatenate([recording[:period_len]] + [slices[i] for i in good])
rec_q = check_recording(checked[:, 0], sweep, SAMPLE_RATE, T_SWEEP, T_IDLE, mic_name=mic_label)
rir_q = check_rir(rir, SAMPLE_RATE, mic_name=mic_label + rir_label)
recommend_actions([{"mic": mic_label, "recording": rec_q, "rir": rir_q}], T_SWEEP, T_IDLE,
                  n_repetitions=N_REPETITIONS, n_rejected=n_rejected,
                  repetition_mode=REPETITION_MODE,
                  unstable_bands=similarity["unstable"] if similarity else None)
plt.show()
