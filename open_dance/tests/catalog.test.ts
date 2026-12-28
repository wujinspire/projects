import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import { artwork, music, songs, stage } from '../src/catalog'
import { chart, danceAt, target } from '../src/dance'
import { Judge } from '../src/score'

test('Every entry has distinct audio, artwork and choreography', () => {
  assert.deepEqual(
    songs.map((s) => s.id),
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60],
  )
  assert.equal(songs.filter((s) => s.genre.startsWith('K-pop')).length, 10)
  assert.equal(songs[0].duration, 60)
  assert.ok(songs.every((s) => s.volume > 0 && s.volume <= 1))
  assert.ok(songs.every((s) => s.duration >= 60 && s.duration <= 300))
  assert.ok(songs.filter((s) => Math.abs(s.duration - 180) <= 30).length > 10)
  for (const resolve of [music, artwork]) {
    const hashes = songs.map((song) => {
      const file = readFileSync('public' + resolve(song).split('?')[0])
      assert.ok(file.length > 0)
      return createHash('sha256').update(file).digest('hex')
    })
    assert.equal(new Set(hashes).size, songs.length)
  }
  const charts = songs.map((song) =>
    chart(song)
      .map((c) => c.step)
      .join(' '),
  )
  assert.equal(new Set(charts).size, songs.length)
  for (const path of new Set(songs.map(stage))) {
    assert.ok(readFileSync('public' + path).length > 0)
  }
})

test('All songs distinguish motion, stillness and dancing one beat late', () => {
  let total = 0
  let worst = 10000
  let bestStill = 0
  let bestLate = 0
  for (const song of songs) {
    const cues = chart(song)
    const correct = new Judge(cues)
    const late = new Judge(cues)
    const still = new Judge(cues)
    const period = 60 / song.bpm
    const pose = target('open')
    let index = 0
    for (let frame = 0; frame < song.duration * 20; frame++) {
      const t = frame / 20
      const beat = (t - song.offset) / period
      while (index < cues.length && cues[index].beat <= beat) index++
      const body = danceAt(cues, index, beat)
      correct.sample(t + 0.08, body)
      late.sample(t + period, body)
      still.sample(t, pose)
    }
    const last = cues.at(-1)!
    assert.equal(last.beat, song.lastBeat, song.title)
    assert.ok(last.time < song.duration - 1, song.title)
    assert.equal(correct.hits.length, cues.length, song.title)
    assert.equal(correct.score, 10000, song.title)
    assert.ok(still.score < 200, song.title)
    assert.ok(late.score < 8200, song.title)
    total += cues.length
    worst = Math.min(worst, correct.score)
    bestStill = Math.max(bestStill, still.score)
    bestLate = Math.max(bestLate, late.score)
  }
  console.log({ songs: songs.length, total, worst, bestStill, bestLate })
})
