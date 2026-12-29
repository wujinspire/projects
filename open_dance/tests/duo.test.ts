import assert from 'node:assert/strict'
import test from 'node:test'

import { frameSize, nextCapture } from '../src/camera'
import { chart, target } from '../src/dance'
import type { Body, Cue } from '../src/dance'
import {
  AutoDuo,
  cameraHint,
  candidate,
  canJoin,
  confirmedCount,
  distinct,
  pairHint,
  Partners,
  startPrompt,
} from '../src/duo'
import { faceCropLimit } from '../src/portraits'
import { empty, handsUp, Judge, nobody, parts, solo } from '../src/score'
import type { Frame, Players, Scoring } from '../src/score'
import songs from '../src/tracks.json'

const cues = chart(songs[0])

function person(x: number, pose: Body = target('open')): Frame {
  return { ...empty, body: pose, x }
}

function join(seats: Partners, pair: Players, now: number) {
  seats.place(pair, now - 120)
  seats.place(pair, now - 60)
  return seats.place(pair, now)
}

test('Mirrored left and right seats survive reordered detections, gaps and re-entry', () => {
  const seats = new Partners()
  const a = person(0.18)
  const b = person(0.73, target('cross'))
  assert.deepEqual(join(seats, [b, a], 10), [a, b])
  assert.deepEqual(seats.place([a, b], 75), [a, b])
  assert.deepEqual(seats.place([b, empty], 140), [empty, b])
  assert.deepEqual(seats.place(nobody, 205), nobody)
  assert.deepEqual(seats.place([empty, a], 460), [a, empty])
  assert.deepEqual(seats.place([a, b], 570), [a, b])
  assert.deepEqual(join(seats, [b, empty], 2600), [empty, b])
  assert.equal(solo([empty, b]), b)
})

test('Tracks keep their direction across a short crossing and drop an ambiguous frame', () => {
  const seats = new Partners()
  join(seats, [person(0.2), person(0.8)], -100)
  for (const [i, x] of [0.2, 0.28, 0.36, 0.44, 0.5, 0.59, 0.67, 0.74].entries()) {
    const a = person(x)
    const b = person(1 - x, target('star'))
    const ordered: Players = x < 0.5 ? [a, b] : [b, a]
    if (x === 0.5) assert.deepEqual(seats.place([a, empty], i * 100), nobody)
    else assert.deepEqual(seats.place(ordered, i * 100), [a, b])
  }
})

test('A duplicate next to a lone dancer cannot take over the other player’s score', () => {
  const seats = new Partners()
  const left = person(0.25)
  const right = person(0.75)
  join(seats, [left, right], 10)
  assert.deepEqual(seats.place([left, person(0.35)], 100), [left, empty])
  assert.deepEqual(seats.place([person(0.63), right], 180), [empty, right])
  assert.deepEqual(join(seats, [left, person(0.35)], 2700), [left, empty])
  assert.deepEqual(join(seats, [left, right], 2920), [left, right])
})

test('A sudden duplicate cannot follow a moving player across to the other seat', () => {
  for (const flip of [false, true]) {
    const seats = new Partners()
    const pair = (a: number, b: number): Players =>
      flip ? [person(1 - b), person(1 - a)] : [person(a), person(b)]
    join(seats, pair(0.319, 0.735), 100)
    const moving = pair(0.404, 0.74)
    assert.deepEqual(seats.place(moving, 183), moving)
    const ghost = pair(0.636, 0.733)
    assert.deepEqual(seats.place(ghost, 266), flip ? [ghost[0], empty] : [empty, ghost[1]])
    const back = pair(0.317, 0.736)
    assert.deepEqual(seats.place(back, 349), back)
  }
})

test('Ignore sudden jumps on either side but allow movement after a gap', () => {
  for (const flip of [false, true]) {
    const seats = new Partners()
    const pair = (x: number): Players =>
      flip ? [person(1 - x), person(0.75)] : [person(0.25), person(x)]
    const start = pair(0.75)
    join(seats, start, 0)
    const one: Players = flip ? [empty, start[1]] : [start[0], empty]
    assert.deepEqual(seats.place(pair(0.46), 83), one)
    assert.deepEqual(seats.place(pair(0.41), 166), one)
    assert.deepEqual(seats.place(start, 250), start)
    const moved = pair(0.46)
    assert.deepEqual(seats.place(moved, 500), moved)
  }
})

test('A new player must persist for three frames, a confirmed player can miss frames', () => {
  const seats = new Partners()
  const left = person(0.23)
  const right = person(0.74)
  assert.deepEqual(join(seats, [left, empty], 200), [left, empty])
  for (const t of [260, 320]) assert.deepEqual(seats.place([left, right], t), [left, empty])
  assert.deepEqual(seats.place([left, empty], 380), [left, empty])
  assert.deepEqual(join(seats, [left, right], 600), [left, right])
  assert.deepEqual(seats.place([left, empty], 660), [left, empty])
  assert.deepEqual(seats.place([left, right], 730), [left, right])
})

test('Collapsed joints cannot claim a new seat or remove a confirmed player', () => {
  const seats = new Partners()
  const pose = target('open')
  pose.rightArm[2] = pose.rightArm[1]
  const left = person(0.23)
  const right = person(0.74)
  const uncertain = person(0.74, pose)
  assert.deepEqual(join(seats, [left, uncertain], 200), [left, empty])
  assert.deepEqual(join(seats, [left, right], 400), [left, right])
  assert.deepEqual(seats.place([left, uncertain], 480), [left, uncertain])
})

test('A confirmed face can keep a portrait without making a hidden arm eligible for points', () => {
  const pose = target('open')
  pose.leftArm[2] = pose.leftArm[1]
  const left = { ...person(0.26, pose), face: true }
  const pair: Players = [left, person(0.76)]
  const photos = new Partners('portrait')
  assert.deepEqual(photos.place(pair, 100), nobody)
  assert.deepEqual(photos.place(pair, 200), nobody)
  assert.deepEqual(photos.place(pair, 300), pair)
  assert.deepEqual(join(new Partners(), pair, 300), [empty, pair[1]])
})

test('Close faces get separate square crops in both landscape and portrait frames', () => {
  const a = { x: 0.4, y: 0.2 }
  const b = { x: 0.52, y: 0.44 }
  const side = faceCropLimit(a, b, 1280, 720)
  assert.ok(side / 2 < 0.24 * 720)
  assert.equal(faceCropLimit(b, a, 1280, 720), side)
  assert.ok(faceCropLimit(a, b, 720, 1280) > side)
  assert.equal(faceCropLimit(a, a, 1280, 720), 0)
})

test('One body cannot trigger two-player mode, even if two faces are visible', () => {
  const a = person(0.3)
  const b = person(0.75)
  const face = { ...empty, face: true, facing: true }
  assert.equal(canJoin([a, b]), true)
  assert.equal(canJoin([a, face]), false)
  assert.equal(canJoin([face, face]), false)
  assert.match(cameraHint([face, face], 'auto'), /Both step back/)
  assert.equal(canJoin([a, person(0.34)]), false)
  assert.match(pairHint([a, face]), /P2/)
  assert.match(pairHint([empty, b]), /P1/)
  assert.equal(pairHint([a, b]), '')
})

test('Automatic mode checks the second body before joining, manual mode gives positioning help', () => {
  const left = person(0.28)
  const partial = target('open')
  partial.leftArm[2].v = 0
  const right = person(0.73, partial)
  assert.equal(canJoin([left, right]), false)
  assert.match(cameraHint([left, right], 'auto'), /Stand apart/)
  assert.match(cameraHint([left, right], 'duo'), /P2.*left arm/)
  assert.equal(canJoin([left, { ...right, face: true }]), true)
  assert.match(cameraHint([left, person(0.76)], 'auto'), /Checking for two/)
  assert.match(cameraHint([person(0.45), person(0.55)], 'duo'), /farther apart/)
  assert.equal(cameraHint([left, empty], 'auto'), '')
  assert.equal(cameraHint([empty, left], 'solo'), '')
})

test('A brief or same-side second detection cannot lock a solo dancer into a duo', () => {
  const auto = new AutoDuo()
  const a = person(0.2)
  const pair: Players = [a, person(0.75)]
  for (let t = 0; t < 1000; t += 100) {
    assert.equal(auto.observe([a, person(0.45)], t), false)
  }
  for (let t = 1000; t < 1800; t += 100) assert.equal(auto.observe(pair, t), false)
  assert.equal(auto.observe([a, empty], 1800), false)
  for (let t = 2000; t < 2800; t += 200) assert.equal(auto.observe(pair, t), false)
  assert.equal(auto.observe(pair, 2800), true)
  assert.equal(auto.observe([a, empty], 3000), true)
  assert.equal(auto.canStart([a, empty], 3000), false)
  assert.equal(auto.observe([a, empty], 3300), false)
  assert.equal(auto.observe(pair, 3400), false)
})

test('Show an opening head count only when the fresh frame matches the confirmed mode', () => {
  const pair: Players = [person(0.25), person(0.75)]
  assert.equal(confirmedCount(nobody, false), undefined)
  assert.equal(confirmedCount([pair[0], empty], true), undefined)
  assert.equal(confirmedCount(pair, false), undefined)
  assert.equal(confirmedCount([empty, pair[1]], false), 1)
  assert.equal(confirmedCount(pair, true), 2)
})

test('Camera sampling preserves 24 fps, caps fast cameras and ignores repeated frames', () => {
  for (const fps of [12, 24, 25, 30, 60]) {
    for (const mode of ['auto', 'solo', 'duo'] as const) {
      let due = 0
      let count = 0
      for (let f = 0; f < 2 * fps; f++) {
        const time = f / fps
        const next = nextCapture(time, due, mode)
        if (next === undefined) continue
        assert.equal(nextCapture(time, next, mode), undefined)
        due = next
        count++
      }
      const limit = Math.min(fps, mode === 'auto' ? 12 : 24)
      assert.ok(Math.abs(count - 2 * limit) <= 1, mode + ' at ' + fps + ' fps')
      assert.ok(nextCapture(9, due, mode)! > 9)
    }
  }
})

test('Camera inference bounds landscape and portrait buffers without stretching either dancer', () => {
  assert.equal(frameSize(720, 1280), undefined)
  assert.equal(frameSize(640, 480), undefined)
  assert.deepEqual(frameSize(1920, 1080), {
    resizeWidth: 1280,
    resizeHeight: 720,
    resizeQuality: 'low',
  })
  assert.equal(frameSize(1080, 1920)?.resizeWidth, 720)
  assert.equal(frameSize(3840, 2160)?.resizeHeight, 720)
})

test('Automatic duo confirmation needs enough consecutive frames and tolerates one brief loss', () => {
  const auto = new AutoDuo()
  const pair: Players = [person(0.2), person(0.75)]
  for (const t of [0, 400, 800, 1200]) assert.equal(auto.observe(pair, t), false)
  assert.equal(auto.canStart(pair, 1200), false)
  assert.equal(auto.observe(pair, 1350), true)
  assert.equal(auto.canStart(pair, 1350), true)
  const turned = target('raise')
  turned.leftArm[2].v = 0
  const both: Players = [pair[0], person(0.75, turned)]
  assert.equal(canJoin(both), false)
  assert.equal(auto.observe(nobody, 1420), true)
  for (const t of [1490, 1690, 1890]) assert.equal(auto.observe(both, t), true)
  assert.equal(auto.canStart(both, 1890), true)
  assert.equal(auto.canStart(pair, 2399), false)
  assert.equal(auto.observe(pair, 2400), false)
})

test('Relaxed hands-free start tolerates cropped feet but still needs both hands', () => {
  const pose = target('raise')
  pose.leftLeg[2].v = 0
  assert.equal(handsUp(pose, true), true)
  assert.equal(handsUp(pose), false)
  pose.leftArm[2].v = 0
  assert.equal(handsUp(pose, true), false)
  assert.equal(handsUp(target('Ldisco'), true), false)
  assert.equal(handsUp(target('open'), true), false)
})

test('An angled camera can see one raised hand lower than the other', () => {
  for (const side of ['leftArm', 'rightArm'] as const) {
    const pose = target('raise')
    const level = pose[side][0].y
    const height = pose.leftLeg[0].y - level
    pose[side][2].y = level - height * 0.3
    assert.equal(handsUp(pose, true), true)
    assert.equal(handsUp(pose), false)
    pose[side][2].y = level - height * 0.2
    assert.equal(handsUp(pose, true), false)
  }
})

test('The start prompt identifies which player still needs to raise both hands', () => {
  const up = person(0.25, target('raise'))
  const waiting = person(0.75)
  assert.match(startPrompt([up, waiting], 'duo', 'relaxed'), /P2/)
  assert.match(startPrompt([waiting, up], 'duo', 'relaxed'), /P1/)
  assert.match(startPrompt([up, up], 'duo', 'relaxed'), /Both raise/)
  assert.doesNotMatch(startPrompt([up, waiting], 'solo', 'relaxed'), /P1|P2/)
})

function project(pose: Body, x: number, scale: number) {
  const marks = Array.from({ length: 33 }, () => ({ x: 1 - x, y: 0.3, visibility: 1 }))
  for (const [i, key] of parts.entries()) {
    for (const [j, point] of pose[key].entries()) {
      const k = [11, 12, 23, 24][i] + 2 * j
      marks[k] = {
        x: 1 - x - (scale * point.x) / 1280,
        y: 0.91 + (scale * point.y) / 720,
        visibility: point.v,
      }
    }
  }
  return candidate(marks, 1280, 720)!
}

test('Duplicate torso or head detections and extra candidates do not create extra seats', () => {
  const a = project(target('open'), 0.22, 1)
  const b = project(target('star'), 0.74, 0.65)
  const c = project(target('rest'), 0.46, 0.6)
  assert.deepEqual(distinct([null, b, a]), [a, b])
  assert.deepEqual(distinct([a, { ...a, x: a.x + 0.03 }]), [a])
  assert.deepEqual(distinct([{ ...a, x: a.x + 0.16, quality: 0 }, a]), [a])
  assert.deepEqual(distinct([b, { ...c, quality: 1 }, a]), [a, b])
})

function perform(scoring: Scoring, sample: (cue: Cue, i: number) => Body | null, delay = 0) {
  const judge = new Judge(cues, scoring)
  for (const [i, cue] of cues.entries()) judge.sample(cue.time + delay, sample(cue, i))
  judge.advance(Infinity)
  return judge
}

test('Relaxed grading rewards approximate gestures and natural timing, but not replaying a pose', () => {
  function approximate(cue: Cue) {
    const user = structuredClone(cue.pose)
    user.leftArm[1].y += 23
    user.leftArm[2].y += 58
    user.rightArm[2].x -= 43
    user.leftLeg[1].x -= 22
    return user
  }
  const easy = perform('relaxed', approximate, 0.245)
  const strict = perform('strict', approximate, 0.245)
  const still = perform('relaxed', () => target('open'))
  assert.ok(easy.score > 7800)
  assert.ok(easy.score > strict.score + 1500)
  assert.ok(still.score < 200)
  assert.equal(perform('relaxed', () => null).score, 0)
  assert.equal(perform('relaxed', (c) => c.pose, 0.48).score, 0)
  console.log('Approximate gestures', {
    relaxed: easy.score,
    strict: strict.score,
    still: still.score,
  })
})

test('Same steps at two distances give identical scores regardless of face and side', () => {
  for (const mode of ['relaxed', 'strict'] as const) {
    const a = perform(mode, (cue) => project(cue.pose, 0.23, 1.04).body)
    const b = perform(mode, (cue) => project(cue.pose, 0.79, 0.64).body)
    assert.equal(a.score, 10000)
    assert.equal(a.score, b.score)
    assert.equal(a.longest, b.longest)
    assert.deepEqual(
      a.hits.map((h) => h.score),
      b.hits.map((h) => h.score),
    )
  }
})

test('One missing player loses only their own points and combo', () => {
  const a = perform('relaxed', (cue) => cue.pose)
  const b = perform('relaxed', (cue, i) => (i >= 30 && i < 40 ? null : cue.pose))
  assert.equal(a.longest, cues.length)
  assert.equal(b.longest, Math.max(30, cues.length - 40))
  assert.equal(b.score, Math.round((10000 * (cues.length - 10)) / cues.length))
  for (let i = 30; i < 40; i++) {
    assert.equal(a.hits[i].score, 100)
    assert.equal(b.hits[i].score, 0)
    assert.equal(b.hits[i].pose, null)
  }
})

test('Visible arms can score without hips, but a face or hidden limbs cannot', () => {
  const upper = target('open')
  for (const key of ['leftLeg', 'rightLeg'] as const) {
    for (const p of upper[key]) p.v = 0
  }
  const { body } = project(upper, 0.28, 0.8)
  const judge = new Judge(cues.slice(0, 1), 'relaxed')
  judge.sample(cues[0].time, body)
  judge.advance(Infinity)
  assert.deepEqual(judge.hits[0].parts, [1, 1, 0, 0, 0])
  assert.equal(judge.score, 6000)
  upper.leftArm[2].v = 0
  assert.equal(project(upper, 0.28, 0.8), null)
  const face = { ...empty, face: true, facing: true }
  assert.equal(canJoin([face, face]), false)
  assert.match(pairHint([face, person(0.8)]), /P1, step back/)
})

test('Both grading modes are symmetric across the full catalog, at different scales and offsets', () => {
  for (const track of songs) {
    const dance = chart(track)
    for (const mode of ['relaxed', 'strict'] as const) {
      const left = new Judge(dance, mode)
      const right = new Judge(dance, mode)
      for (const [i, cue] of dance.entries()) {
        const delay = ((i % 5) - 2) * 0.09
        const pose = structuredClone(cue.pose)
        pose.leftArm[1].y += 24
        pose.rightLeg[1].x -= 13
        left.sample(cue.time + delay, project(pose, 0.25, 0.96).body)
        right.sample(cue.time + delay, project(pose, 0.75, 0.68).body)
      }
      left.advance(Infinity)
      right.advance(Infinity)
      assert.equal(left.score, right.score, track.title)
      assert.equal(left.longest, right.longest)
      assert.deepEqual(
        left.hits.map((h) => h.grade),
        right.hits.map((h) => h.grade),
      )
    }
  }
})
