import assert from 'node:assert/strict'
import test from 'node:test'

import { Line3, Vector3 } from 'three'

import { armRig } from '../src/avatar'
import { songs } from '../src/catalog'
import { coachWidth, outfit } from '../src/coach'
import { chart, danceAt, target } from '../src/dance'
import type { Point, Pose, Step } from '../src/dance'
import { crossed } from '../src/gestures'
import { moves } from '../src/moves'
import { compare, parts, readBody } from '../src/score'
import type { Mark } from '../src/score'

const arms = [-1, 1].map((s) => armRig(outfit(1), s))
type Digit = ReturnType<typeof armRig>['thumb']

function tip(digit: Digit) {
  return digit.tip.localToWorld(new Vector3(0, -digit.length, 0))
}

function checkFingers(arm: ReturnType<typeof armRig>, bone: Line3, clearance: number, why: string) {
  for (const digit of [arm.thumb, ...arm.fingers]) {
    const end = tip(digit)
    const nearest = bone.closestPointToPoint(end, true, new Vector3())
    assert.ok(nearest.distanceTo(end) > clearance, why)
  }
}

function projected(pose: Pose) {
  const marks: Mark[] = Array.from({ length: 33 }, () => ({ x: 0, y: 0, visibility: 0 }))
  function mark(i: number, x: number, y: number) {
    marks[i] = { x: 0.5 - x / 1280, y: 0.9 + y / 720 }
  }
  for (const [i, part] of parts.entries()) {
    pose[part].forEach((p, j) => mark([11, 12, 23, 24][i] + 2 * j, p.x, p.y))
  }
  for (const [i, arm] of arms.entries()) {
    arm.update(pose)
    const digits = [arm.fingers[3], arm.fingers[0], arm.thumb]
    for (const [j, digit] of digits.entries()) {
      const p = tip(digit)
      mark(17 + i + j * 2, p.x, -p.y)
    }
  }
  return readBody(marks, 1280, 720)!
}

test('Mirrored 3D fingertips show the same palms that strict scoring requests', () => {
  for (const step of ['open', 'raise', 'up', 'fan'] as const) {
    assert.deepEqual(projected(target(step)).palms, [1, 1], step)
  }
  for (const step of ['rest', 'star', 'wing'] as const) {
    assert.deepEqual(projected(target(step)).palms, [-1, -1], step)
  }
  assert.deepEqual(projected(target('Lreach')).palms, [1, -1])
  assert.deepEqual(projected(target('Rreach')).palms, [-1, 1])
  for (const move of Object.keys(moves)) {
    for (const side of ['L', 'R']) {
      const step = (side + move) as Step
      const pose = target(step)
      assert.deepEqual(compare(projected(pose), pose).slice(0, 2), [1, 1], step)
    }
  }
})

test('Relaxed thumbs face inward at the opening, then wrap outside a closed fist', () => {
  const song = songs[0]
  const cues = chart(song)
  for (const [i, arm] of arms.entries()) {
    const side = i ? 1 : -1
    for (const t of [0.46, 2.6]) {
      arm.update(danceAt(cues, 0, ((t - song.offset) * song.bpm) / 60))
      const thumb = tip(arm.thumb)
      const index = tip(arm.fingers[0])
      assert.ok(side * (thumb.x - index.x) < 0)
      assert.ok(thumb.z > arm.palm.position.z)
    }
    arm.update(target('flex'))
    const thumb = arm.palm.worldToLocal(tip(arm.thumb))
    for (const finger of arm.fingers) {
      const end = arm.palm.worldToLocal(tip(finger))
      assert.ok(end.y > -17 && end.z > 0)
      assert.ok(thumb.z > end.z + 6)
    }
    arm.update(target(i ? 'Rdisco' : 'Ldisco'))
    assert.ok(arm.palm.worldToLocal(tip(arm.fingers[0])).y < -36)
    assert.ok(arm.palm.worldToLocal(tip(arm.fingers[1])).y > -17)
    arm.update(target(i ? 'Ldisco' : 'Rdisco'))
    assert.ok(arm.palm.worldToLocal(tip(arm.fingers[0])).y > -17)
  }
})

test('The padded fingers come together for a flat palm and spread for a fan', () => {
  for (const arm of arms) {
    const width = (step: Step) => {
      arm.update(target(step))
      return tip(arm.fingers[0]).distanceTo(tip(arm.fingers[3]))
    }
    assert.ok(width('open') < 22)
    assert.ok(width('fan') > 29)
  }
})

test('Each dance brings the palms together on the clap without crossing fingers', () => {
  for (const song of songs) {
    const cues = chart(song)
    assert.ok(
      cues.some((cue) => cue.step === 'clap'),
      song.title,
    )
    for (const [i, cue] of cues.entries()) {
      if (cue.step !== 'clap' && cues[i - 1]?.step !== 'clap') continue
      for (let frame = 0; frame <= 60; frame++) {
        const pose = danceAt(cues, i, cue.beat - cue.span * (1 - frame / 60))
        const [left, right] = arms.map((arm) => {
          arm.update(pose)
          return [arm.thumb, ...arm.fingers].map((digit) => tip(digit).x)
        })
        const why = song.title + ' / ' + cue.beat
        // The thickest fingertip is just under 12 units in diameter.
        assert.ok(Math.min(...right) - Math.max(...left) >= 12, why)
        if (frame === 60 && cue.step === 'clap') {
          const normals = arms.map((arm) =>
            new Vector3(0, 0, 1).applyQuaternion(arm.palm.quaternion),
          )
          assert.ok(normals[0].dot(normals[1]) < -0.8, why)
          const [a, b] = arms.map((arm) => tip(arm.fingers[1]))
          assert.ok(a.distanceTo(b) < 14, why)
        }
      }
    }
  }
})

test('Fingertips stay clear of the thighs as each dance starts', () => {
  const point = (p: Point) => new Vector3(p.x, -p.y, p.z)
  for (const song of songs) {
    const cues = chart(song)
    for (let frame = 0; frame < cues[0].time * 60; frame++) {
      const beat = ((frame / 60 - song.offset) * song.bpm) / 60
      const pose = danceAt(cues, 0, beat)
      for (const [side, arm] of arms.entries()) {
        arm.update(pose)
        const [hip, knee] = side ? pose.rightLeg : pose.leftLeg
        const thigh = new Line3(point(hip), point(knee))
        checkFingers(arm, thigh, 35, song.title + ' / ' + frame)
      }
    }
  }
})

test('Crossed wrists form an X and the fingers clear the opposite sleeve', () => {
  const cross = target('cross')
  assert.ok(crossed(cross))
  assert.ok(Math.abs(cross.leftArm[2].y - cross.rightArm[2].y) < 10)
  for (const song of songs) {
    const cues = chart(song)
    for (const [i, cue] of cues.entries()) {
      if (cue.step !== 'cross' && cues[i - 1]?.step !== 'cross') continue
      for (let frame = 0; frame <= 60; frame++) {
        const pose = danceAt(cues, i, cue.beat - cue.span * (1 - frame / 60))
        for (const arm of arms) arm.update(pose)
        for (const [side, arm] of arms.entries()) {
          const other = arms[1 - side]
          const sleeve = new Line3(other.lower.position, other.palm.position)
          checkFingers(arm, sleeve, 19, song.title + ' / ' + cue.beat)
        }
      }
    }
  }
})

test('Wrists and fingers stay in view and move continuously at 60 fps across the catalogue', () => {
  for (const song of songs) {
    const degreesPerFrame = song.id === 1 || song.id === 51 ? 12 : 15
    const limit = (degreesPerFrame * Math.PI) / 180
    const cues = chart(song)
    let i = 0
    const previous: Vector3[][] = [[], []]
    for (let frame = 0; frame < song.duration * 60; frame++) {
      const time = frame / 60
      while (cues[i]?.time < time) i++
      const pose = danceAt(cues, i, ((time - song.offset) * song.bpm) / 60)
      for (const [side, arm] of arms.entries()) {
        const last = arm.palm.quaternion.clone()
        arm.update(pose)
        const digits = [arm.thumb, ...arm.fingers]
        const why = song.title + ' / ' + time
        const now = digits.map((digit) => {
          const p = tip(digit)
          assert.ok(Math.abs(p.x) + 7 < coachWidth / 2, why)
          return arm.palm.worldToLocal(p)
        })
        if (frame) {
          assert.ok(last.angleTo(arm.palm.quaternion) < limit, why)
          for (const [j, p] of now.entries()) assert.ok(p.distanceTo(previous[side][j]) < 3.5, why)
        }
        previous[side] = now
      }
    }
  }
})
