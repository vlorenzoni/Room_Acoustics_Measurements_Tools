import sounddevice as sd
import soundfile as sf
import numpy as np
from pathlib import Path
import datetime
from scipy.signal import fftconvolve
import matplotlib.pyplot as plt
from lib.acoustics import rt

base_folder = Path(__file__).parent.parent
print(base_folder)

# # ENTER. FULL PATH and FILE NAME of the RIR you want to analyze here:
# rir_file = "/Users/apple/Downloads/mic_E_20250126_142624.wav"  

# # Check if rir_file is defined and is a valid file path
# try:
#     if not Path(rir_file).is_file():
#         raise FileNotFoundError("Invalid RIR file path")
# except (NameError, FileNotFoundError, TypeError):
#     from tkinter import Tk
#     from tkinter import filedialog

#     root = Tk()
#     root.withdraw()  # Hide the root window
#     rir_file = filedialog.askopenfilename(
#         title="Select RIR file", initialdir=base_folder, filetypes=[("WAV files", "*.wav")])
#     if not rir_file:
#         print("No file selected. Exiting.")
#         exit()  


# rir,fs = sf.read(rir_file)  # Read the RIR from the file
# plt.figure(figsize=(12, 6))
# plt.plot(rir)
# plt.title('Estimated Room Impulse Response')
# plt.xlabel('Sample')
# plt.ylabel('Amplitude')
# plt.grid()

#plot measured sweep and spectrogram on the same figure
recordeing_file = base_folder / "Recordings" / "pos_test_prob_with_lourdes" / "mic_E_20261028_172428.wav"
recording, fs = sf.read(recordeing_file)  # Read the recording from the file 

plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(recording)
plt.title("Recorded Signal")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude")
plt.xlim(0, len(recording))
plt.grid()
plt.subplot(2, 1, 2)
plt.specgram(recording, Fs=fs, NFFT=1024, noverlap=512)
plt.title("Spectrogram of Recorded Signal")
plt.xlabel("Time [sec]")
plt.ylabel("Frequency [Hz]")
plt.tight_layout()  
plt.show()

# #plot spectrogram of the RIR
# plt.figure(figsize=(12, 6))
# plt.specgram(rir, Fs=fs, NFFT=1024, noverlap=512)
# plt.title('Spectrogram of Estimated Room Impulse Response')
# plt.xlabel('Time [sec]')
# plt.ylabel('Frequency [Hz]')
# plt.colorbar(label='Intensity [dB]')
# plt.show()

