import assert from 'node:assert/strict'
import test from 'node:test'

import { chart, danceAt, drillRange, target } from '../src/dance'
import type { Body, Point, Pose } from '../src/dance'
import {
  captureTime,
  compare,
  guidance,
  handsUp,
  Judge,
  parts,
  readBody,
  visible,
} from '../src/score'
import songs from '../src/tracks.json'

const cues = chart(songs[0])
function simulate(bodyAt: (index: number) => Body | null, delay = 0) {
  const judge = new Judge(cues)
  for (const [i, cue] of cues.entries()) judge.sample(cue.time + delay, bodyAt(i))
  judge.advance(90)
  return judge
}

test('Playback and score use the same poses at all hits', () => {
  for (const track of songs) {
    const dance = chart(track)
    assert.ok(dance.length > 20)
    assert.ok(dance.at(-1)!.time > track.duration - 6)
    for (const [i, cue] of dance.entries()) {
      const drawn = danceAt(dance, i + 1, cue.beat)
      assert.deepEqual(compare(drawn, cue.pose), [1, 1, 1, 1, 1])
      assert.notEqual(dance[i - 1]?.step, cue.step)
      assert.ok(!i || cue.time - dance[i - 1].time > 0.69)
    }
  }
})

test('A different move cannot earn a perfect rating for the requested pose', () => {
  const moves = new Map(songs.flatMap(chart).map((cue) => [cue.step, cue]))
  for (const goal of moves.values()) {
    for (const actual of moves.values()) {
      if (actual.step === goal.step) continue
      const judge = new Judge([goal])
      judge.sample(goal.time, actual.pose)
      judge.advance(Infinity)
      assert.notEqual(judge.hits[0].grade, 'PERFECT', actual.name + ' → ' + goal.name)
    }
  }
})

test('Every cue fits inside an eight-beat loop, including the last one', () => {
  for (const track of songs) {
    for (const cue of chart(track)) {
      const { start, end } = drillRange(track, cue)
      assert.ok(start > 0 && start < cue.time && cue.time < end && end < track.duration)
      assert.ok(Math.abs(((end - start) * track.bpm) / 60 - 8) < 0.001)
    }
  }
})

function camera(pose: Pose, jitter = 0) {
  const points = Array.from({ length: 33 }, () => ({ x: 0, y: 0 }))
  for (const [i, part] of parts.entries()) {
    pose[part].forEach(({ x, y }: Point, j: number) => {
      const noise = jitter * Math.sin(j * 15 + i + y)
      points[[11, 12, 23, 24][i] + j * 2] = {
        x: 0.5 - ((x + noise) * 0.88) / 1280,
        y: ((y + noise) * 0.88) / 720 + 0.91,
      }
    })
  }
  return readBody(points, 1280, 720)!
}

test('Mirroring, aspect ratio and distance do not affect matching', () => {
  const exact = simulate((i) => camera(cues[i].pose))
  assert.equal(exact.score, 10000)
  assert.equal(exact.longest, cues.length)
  assert.ok(simulate((i) => camera(cues[i].pose, 10), 0.13).score > 8700)
  assert.ok(simulate((i) => camera(cues[i].pose), 0.28).score < 7500)
  assert.equal(simulate((i) => camera(cues[i].pose), 0.5).score, 0)
  assert.ok(compare(target('Lsky'), target('Rsky'))[0] < 0.1)
})

test('A still image, missing frames or hidden limbs do not earn full points', () => {
  assert.ok(simulate(() => target('open')).score < 200)
  assert.equal(simulate(() => null).score, 0)
  const partial = simulate((i) => {
    const body = structuredClone(cues[i].pose)
    body.leftArm[2].v = 0
    body.leftLeg[2].v = 0
    return body
  })
  assert.ok(partial.score <= 5500)
})

test('A noisy 20 Hz continuous performance beats an off-beat one', () => {
  function perform(delay: number) {
    const judge = new Judge(cues)
    for (let i = 0; i < 1800; i++) {
      const t = i / 20
      const beat = ((t - delay - songs[0].offset) * songs[0].bpm) / 60
      const index = cues.filter((c) => c.beat <= beat).length
      judge.sample(t, camera(danceAt(cues, index, beat), 6))
    }
    return judge.score
  }
  const match = perform(0.08)
  const late = perform(0.52)
  console.log({ match, late, still: simulate(() => target('open')).score })
  assert.ok(match > 9500)
  assert.ok(late < match * 0.72)
})

test('Practice converts capture and display latency to song time at each speed', () => {
  const cue = cues[0]
  for (const playbackRate of [0.5, 0.75, 1]) {
    const currentTime = cue.time + 0.35 * playbackRate
    const t = captureTime({ currentTime, playbackRate }, 100 + 250)
    assert.ok(Math.abs(t - cue.time) < 0.001)
    const judge = new Judge([cue])
    judge.sample(t, cue.pose)
    judge.advance(Infinity)
    assert.equal(judge.hits[0].score, 100)
  }
})

test('Casting delay shifts sample timing without widening the timing window', () => {
  function perform(delay: number, compensation: number) {
    const judge = new Judge(cues)
    for (const cue of cues) judge.sample(cue.time + delay, cue.pose, compensation)
    judge.advance(Infinity)
    return judge
  }
  const delayed = perform(0.25, 0)
  assert.ok(delayed.score < 8000)
  const synced = perform(0.25, 250)
  assert.equal(synced.score, 10000)
  assert.equal(synced.longest, cues.length)
  assert.ok(perform(0, 250).score < delayed.score)
  assert.equal(perform(0.65, 250).score, 0)

  const judge = new Judge(cues.slice(0, 2))
  judge.sample(cues[0].time + 0.25, cues[0].pose)
  judge.advance(cues[0].time + 0.5)
  judge.sample(cues[1].time + 0.25, cues[1].pose, 250)
  judge.advance(Infinity)
  assert.deepEqual(
    judge.hits.map((h) => h.score),
    [delayed.hits[0].score, 100],
  )
})

test('Both grading modes include exactly 340 ms on either edge after compensation', () => {
  for (const mode of ['relaxed', 'strict'] as const) {
    for (const ms of [-341, -340, 340, 341]) {
      const judge = new Judge(cues, mode)
      for (const cue of cues) judge.sample(cue.time + (ms + 175) / 1000, cue.pose, 175)
      judge.advance(Infinity)
      const inside = Math.abs(ms) === 340
      for (const hit of judge.hits) assert.equal(hit.score > 0, inside, mode + ' ' + ms)
    }
  }
})

test('Review shows the winning sample in the same orientation and scale as the goal', () => {
  const judge = new Judge(cues)
  for (const cue of cues) {
    judge.sample(cue.time - 0.24, camera(target('rest')))
    judge.sample(cue.time, camera(cue.pose))
    judge.sample(cue.time + 0.3, camera(target('rest')))
  }
  judge.advance(Infinity)
  for (const hit of judge.hits) {
    const goal = cues[hit.index].pose
    assert.ok(hit.pose)
    assert.deepEqual(compare(hit.pose, goal), hit.parts)
    for (const part of parts) {
      const hand = hit.pose[part][2]
      assert.ok(Math.hypot(hand.x - goal[part][2].x, hand.y - goal[part][2].y) < 0.001)
    }
  }
})

test('Review leaves missing limbs and uncaptured beats blank', () => {
  const judge = new Judge(cues)
  const partial = camera(cues[0].pose)
  partial.leftArm[2].v = 0
  judge.sample(cues[0].time, partial)
  judge.advance(Infinity)
  assert.equal(visible(judge.hits[0].pose!.leftArm), false)
  assert.equal(judge.hits[0].parts[0], 0)
  assert.equal(judge.hits[0].hint, 'Keep your left arm in view')
  partial.rightLeg[2].v = 0
  assert.equal(guidance(partial), 'Step back to show your right foot')
  assert.equal(judge.hits[1].pose, null)
})

test('Coaching distinguishes timing, arm direction and elbow bend', () => {
  function tip(pose: Pose, delta = 0) {
    const judge = new Judge([cues[0]])
    judge.sample(cues[0].time + delta, pose)
    judge.advance(Infinity)
    return judge.hits[0].hint
  }
  assert.equal(tip(target('open'), 0.21), 'A little earlier')
  assert.equal(tip(target('open'), -0.2), 'A little later')
  assert.equal(tip(target('flex')), 'Straighten your left arm')
  const pose = target('open')
  pose.rightArm[1].y += 74
  pose.rightArm[2].y += 148
  assert.equal(tip(pose), 'Raise your right arm')
  pose.rightArm[1].y -= 148
  pose.rightArm[2].y -= 296
  assert.equal(tip(pose), 'Lower your right arm')
})

test('Only visible hands held above the shoulders can trigger a start', () => {
  assert.equal(handsUp(null), false)
  assert.equal(handsUp(target('open')), false)
  assert.equal(handsUp(target('Ldisco')), false)
  assert.equal(handsUp(target('star')), true)
  assert.equal(handsUp(target('raise')), true)
  const cropped = target('up')
  cropped.leftLeg[2].v = 0.1
  assert.equal(handsUp(cropped), false)
})

test('Small landmark jitter while holding still does not count as a dance move', () => {
  const judge = new Judge(cues)
  for (let i = 0; i < 1800; i++) {
    const body = target('open')
    for (const [k, part] of parts.entries()) {
      for (const [m, point] of body[part].entries()) {
        point.x += 6 * Math.sin(i * 0.62 + m * 3.13 + k)
        point.y += 6 * Math.sin(i * 0.784 - m * 1.8 + k * 3.3)
      }
    }
    judge.sample(i / 20, body)
  }
  assert.ok(judge.score < 700)
  assert.equal(judge.longest, 1)
})
