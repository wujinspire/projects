import assert from 'node:assert/strict'
import test from 'node:test'

import { MusicClock } from '../src/musicClock'

const playing = { paused: false, seeking: false, playbackRate: 1, readyState: 4 }

test('Rendering interpolates repeated audio timestamps and stays within one sample', () => {
  for (const playbackRate of [0.5, 0.75, 1]) {
    const clock = new MusicClock()
    let last = 1
    for (let frame = 0; frame < 480; frame++) {
      const now = (1000 * frame) / 60
      const currentTime = 1 + (Math.floor(frame / 2) * playbackRate) / 30
      const t = clock.read({ ...playing, currentTime, playbackRate }, now)
      assert.ok(Math.abs(currentTime - t) < 0.033 * playbackRate)
      if (frame > 0) {
        const frames = ((t - last) * 60) / playbackRate
        assert.ok(frames > 0.7 && frames < 1.3)
      }
      last = t
    }
  }
})

test('A stopped, scrubbed, looped or stalled song never drifts away from the audio', () => {
  const clock = new MusicClock()
  const audio = { ...playing, currentTime: 42 }
  assert.equal(clock.read(audio, 0), 42)
  for (let frame = 1; frame <= 20; frame++) {
    assert.ok(clock.read(audio, frame * 16) <= 42.032)
  }
  assert.equal(clock.read({ ...audio, readyState: 2 }, 336), 42)
  assert.equal(clock.read({ ...audio, paused: true }, 352), 42)
  assert.equal(clock.read({ ...audio, seeking: true, currentTime: 42.06 }, 368), 42.06)
  assert.equal(clock.read({ ...audio, currentTime: 38 }, 384), 38)
  assert.equal(clock.read({ ...audio, currentTime: 44 }, 400), 44)
  assert.equal(clock.read({ ...audio, currentTime: 47 }, 3400), 47)
})
