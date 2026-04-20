"""
Generate synthetic EEG data as a .pkl file for use with the GUI.
Produces 8-channel, 250 Hz data with realistic alpha/mu rhythms, noise, and eye-blink artifacts.
"""

import numpy as np
import pickle

SFREQ = 250          # Hz
DURATION = 60        # seconds
N_CHANNELS = 8
CH_NAMES = ['CP4', 'FC5', 'CP3', 'Fz', 'Pz', 'Cz', 'C4', 'Oz']
N_SAMPLES = SFREQ * DURATION
t = np.linspace(0, DURATION, N_SAMPLES, endpoint=False)

rng = np.random.default_rng(42)

def make_eeg(ch_idx):
    # Broadband pink-ish noise (1/f)
    white = rng.standard_normal(N_SAMPLES)
    freqs = np.fft.rfftfreq(N_SAMPLES, 1 / SFREQ)
    freqs[0] = 1  # avoid divide-by-zero
    pink_spectrum = np.fft.rfft(white) / np.sqrt(freqs)
    pink = np.fft.irfft(pink_spectrum, n=N_SAMPLES) * 8e-6  # ~8 µV rms

    # Alpha rhythm (10 Hz, stronger in occipital)
    alpha_amp = 20e-6 if ch_idx == 7 else 8e-6  # Oz gets stronger alpha
    alpha = alpha_amp * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi))

    # Mu rhythm (12 Hz, motor cortex channels CP3/CP4/Cz/C4)
    mu_amp = 12e-6 if ch_idx in (0, 2, 5, 6) else 3e-6
    mu = mu_amp * np.sin(2 * np.pi * 12 * t + rng.uniform(0, 2 * np.pi))

    # Beta (20 Hz, mild)
    beta = 4e-6 * np.sin(2 * np.pi * 20 * t + rng.uniform(0, 2 * np.pi))

    # Slow drift (0.1 Hz)
    drift = 15e-6 * np.sin(2 * np.pi * 0.1 * t)

    # Occasional eye-blink artifacts (large slow transients, mostly frontal)
    blink = np.zeros(N_SAMPLES)
    blink_times = rng.integers(SFREQ * 2, N_SAMPLES - SFREQ, size=18)
    blink_amp = 150e-6 if ch_idx == 3 else 40e-6  # Fz sees biggest blinks
    for bt in blink_times:
        width = int(0.3 * SFREQ)
        win = np.hanning(width * 2)
        end = min(bt + width, N_SAMPLES)
        blink[bt:end] += blink_amp * win[:end - bt]

    return (pink + alpha + mu + beta + drift + blink).astype(np.float32)

data = np.stack([make_eeg(i) for i in range(N_CHANNELS)])  # (8, n_samples)

metadata = {
    'sfreq': SFREQ,
    'ch_names': CH_NAMES,
}

out_path = 'synthetic_eeg.pkl'
with open(out_path, 'wb') as f:
    pickle.dump((data, metadata), f)

print(f"Saved {out_path}")
print(f"  Shape : {data.shape}  ({N_CHANNELS} ch × {N_SAMPLES} samples)")
print(f"  Duration: {DURATION} s @ {SFREQ} Hz")
print(f"  Channels: {CH_NAMES}")
print(f"  RMS per channel (µV): {np.sqrt((data**2).mean(axis=1)) * 1e6}")
