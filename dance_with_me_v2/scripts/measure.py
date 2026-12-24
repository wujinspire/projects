"""Locate a constant dance beat and inspect phase drift across each recording."""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks

HZ = 200


def transients(audio: np.ndarray, rate: int) -> np.ndarray:
    step = rate // HZ
    window = 8 * step
    frames = np.lib.stride_tricks.sliding_window_view(audio, window)[::step]
    bins = np.abs(np.fft.rfft(frames * np.hanning(window), axis=1))[:, :340]
    flux = np.maximum(0, np.diff(np.log(1 + bins * 4), axis=0))
    bass = np.maximum(0, np.diff(bins[:, 1:6], axis=0))
    env = np.zeros(len(frames) - 1)
    for band, weight in [(bass, 2), (flux[:, 6:60], 1), (flux[:, 60:], 1)]:
        hits = band.mean(axis=1)
        env += weight * hits / np.maximum(uniform_filter1d(hits, HZ * 2), hits.mean() / 4 + 1e-8)
    return np.pad(gaussian_filter1d(env, 2), (4, 0))


def analyze(path: Path, expected: float) -> tuple[float, float, int]:
    signal, rate = sf.read(path)
    assert rate % HZ == 0
    y = signal.mean(axis=1) if signal.ndim == 2 else signal
    env = transients(y, rate)
    size = 2**20
    power = np.abs(np.fft.rfft(env - env.mean(), n=size))
    steps = np.arange(77, 161, 0.01)
    bins = steps * size / (60 * HZ)
    energy = sum(power[np.rint(bins * n).astype(int)] / n**0.5 for n in range(1, 5))
    peaks, _ = find_peaks(energy, distance=120)
    peaks = peaks[np.argsort(energy[peaks])[::-1][:6]]
    fit = energy[peaks] * (1 + np.exp(-((steps[peaks] - expected) / 2) ** 2))
    bpm = round(float(steps[peaks[np.argmax(fit)]]), 2)
    period = HZ * 60 / bpm
    count = int(len(env) / period) - 1
    beat = np.arange(count) * period
    shifts = np.arange(-int(period / 2), int(period / 2))
    matrix = env[np.rint(beat[1:, None] + shifts).astype(int)]
    # Emphasize downbeats so a syncopated bass line cannot move the grid by half a beat.
    bars = matrix[:len(matrix) // 4 * 4].reshape(-1, 4, len(shifts))
    accents = bars.mean(axis=1) + bars[:, 3, :]
    phase = shifts[accents.mean(axis=0).argmax()]
    offset = float(phase / HZ)
    if offset < -0.1:
        offset += 60 / bpm
    offsets = [
        shifts[section.mean(axis=0).argmax()] - phase for section in np.array_split(accents, 5)
    ]
    rms = 10 * np.log10(np.mean(y**2))
    deviations = np.abs((np.array(offsets) + period / 2) % period - period / 2)
    quality = matrix.mean(axis=0).max() / matrix.mean()
    print(
        path.stem,
        f'{expected:3} -> {bpm:6.2f} {offset:6.3f}s',
        f'{rms:.1f}dB peak {abs(signal).max():.2f} ratio {quality:4.1f}',
        'drift ms',
        np.round(deviations * 5).astype(int),
        'other',
        np.round(steps[peaks[:3]], 1),
        flush=True,
    )
    bins = len(y) // (rate // 10)
    power = np.mean(y[:bins * (rate // 10)].reshape(bins, -1) ** 2, axis=1)
    last = (np.flatnonzero(power > 0.001)[-1] + 1) / 10
    final_beat = int((last - offset - 0.04) * bpm / 120) * 2
    return bpm, round(offset, 3), final_beat


if __name__ == '__main__':
    for entry in sys.argv[1:]:
        name, tempo = entry.rsplit(':', 1)
        print(analyze(Path(name), float(tempo)))
