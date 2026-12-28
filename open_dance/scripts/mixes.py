"""Cut the original Sound masters and their continuations on musical boundaries."""

import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path(__file__).resolve().parents[1]
MASTERS = BASE / '.studio'
OUTPUT = MASTERS / 'v3/audio'
RATE = 48_000
TARGET_LUFS = -18.5
LEADS = {1: 'Sunset-Rush', 51: 'Cherry-Circuit'}

# Source number, time of the first beat to keep, length in beats, measured tempo.
# Consecutive extensions at the same tempo are kept sample-contiguous.
MIXES = {
    2: (124, .010, [(2, .01, 144, 124), (102, .344, 260, 124)]),
    3: (102, .015, [(3, .015, 128, 102), (103, .397, 134, 102.3)]),
    4: (98, .010, [(4, .01, 112, 98), (104, .812, 80, 98), (4, .01+112*60/98, 18, 98)]),
    5: (128, 0, [(5, 0, 144, 128), (105, .165, 206, 128)]),
    6: (116, .010, [
        (6, .01, 144, 116), (106, .332+10*60/116, 148, 116),
        (116, .1, 88, 116.49), (6, .01+144*60/116, 18, 116),
    ]),
    7: (108, .010, [(7, .01, 136, 108), (107, .125, 174, 108)]),
    8: (104, .040, [
        (8, .04, 136, 104), (108, .275, 296, 104), (128, .255, 58, 104),
    ]),
    9: (112, .005, [(9, .005, 136, 112), (109, .225, 174, 112)]),
    10: (93, 0, [(10, 0, 120, 93), (110, .51+60/93, 96, 93)]),
}
TEMPO = {
    # Follow Cherry Circuit's brass and claps, which lead the low kick peak by about 50 ms.
    1: (120, .01), 51: (122, 0), 52: (104, -.03), 53: (112, -.01), 54: (128, -.005), 55: (116, -.025),
    56: (132, .005), 57: (108, -.01), 58: (126, .222), 59: (120, .11), 60: (134, -.02),
}


def read(source: int) -> np.ndarray:
    if source in LEADS:
        path = MASTERS / 'leads' / f'{LEADS[source]}.wav'
    else:
        path = (MASTERS if source <= 10 else OUTPUT) / f'track{source}.wav'
    x, rate = sf.read(path, dtype='float32')
    assert rate == RATE and x.shape[1] == 2
    if source in (102, 108):
        x = np.concatenate((x, read(source + 10)))
    return x


def edit(song: int) -> np.ndarray:
    bpm, offset, clips = MIXES[song]
    beat = 0
    joined = []
    for source, start, count, measured in clips:
        first = round((offset + beat * 60 / bpm) * RATE)
        beat += count
        end = round((offset + beat * 60 / bpm) * RATE)
        fade = round(.044 * RATE) if joined else first
        x = read(source)
        size = end - first + fade
        pos = round(start * RATE) - fade
        if bpm != measured:
            samples = pos + np.arange(size) * bpm / measured
            k = samples.astype(int)
            assert k[-1] < len(x)-1
            y = x[k] + (x[k+1] - x[k]) * (samples-k).astype('float32')[:, None]
        else:
            y = x[pos:pos + size].copy()
        assert len(y) == size and pos >= 0, (source, len(y), size, pos)
        if joined:
            weight = np.linspace(0, 1, fade, dtype='float32')[:, None]
            joined[-1][-fade:] += weight * (y[:fade]-joined[-1][-fade:])
            y = y[fade:]
        joined.append(y)
    return np.concatenate(joined)


def playback_gain(mp3: Path) -> float:
    """Match integrated loudness using a single playback level for each track."""
    command = [
        'ffmpeg', '-hide_banner', '-nostats', '-threads', '1', '-i', str(mp3),
        '-filter_threads', '1', '-af', 'ebur128=framelog=verbose', '-f', 'null', '-',
    ]
    report = subprocess.run(command, check=True, stderr=subprocess.PIPE, text=True)
    level = float(report.stderr.rsplit('I:', 1)[1].split()[0])
    return round(min(1.0, 10 ** ((TARGET_LUFS - level) / 20)), 3)


def export(song: int) -> tuple[float, float]:
    x = edit(song) if song in MIXES else read(song)
    tail = round(RATE * (1.6 if np.std(x[-4800:]) > .02 else .07))
    x[-tail:] *= np.linspace(1, 0, tail)[:, None] ** 1.5
    if song in LEADS:
        fade = round(RATE * .0015)
        x[:fade] *= np.linspace(0, 1, fade)[:, None]
        folder = MASTERS / 'leads' / 'exports'
        folder.mkdir(exist_ok=True)
        wav = folder / f'{LEADS[song]}.wav'
        mp3 = wav.with_suffix('.mp3')
    else:
        wav = OUTPUT / f'mix{song:02}.wav'
        mp3 = OUTPUT / f'{song:02}.mp3'
    if not mp3.exists():
        sf.write(wav, x, RATE)
        subprocess.run([
            'ffmpeg', '-v', 'error', '-n', '-i', str(wav), '-codec:a', 'libmp3lame',
            '-q:a', '2', str(mp3),
        ], check=True)
    decoded, rate = sf.read(mp3, dtype='float32')
    assert rate == RATE and abs(len(decoded)-len(x)) <= 1152
    return round(len(x) / RATE, 3), playback_gain(mp3)


if __name__ == '__main__':
    table = {}
    for song in sorted([*MIXES, *TEMPO]):
        length, volume = export(song)
        bpm, origin = MIXES[song][:2] if song in MIXES else TEMPO[song]
        table[song] = dict(bpm=bpm, offset=origin, duration=length, volume=volume)
        print(song, table[song], flush=True)
    (OUTPUT / 'mixes.json').write_text(json.dumps(table, indent=2))
