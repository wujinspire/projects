import assert from 'node:assert/strict'
import test from 'node:test'

import { songs } from '../src/catalog'
import { chart, danceAt, target } from '../src/dance'
import type { Point, Pose } from '../src/dance'
import { compare, Judge, parts, readBody } from '../src/score'

function distance(a: Point, b: Point) {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z! - b.z!)
}

test('Joints cross every cue without a position or velocity jump', () => {
  const joints = (pose: Pose) => [
    pose.head,
    ...pose.leftArm,
    ...pose.rightArm,
    ...pose.leftLeg,
    ...pose.rightLeg,
    pose.details!.left.shoe.contact,
    pose.details!.right.shoe.contact,
  ]
  const dt = 0.0001
  for (const song of songs) {
    const cues = chart(song)
    for (const [i, cue] of cues.entries()) {
      const { beat, period } = cue
      const before = joints(danceAt(cues, i, beat - dt / period))
      const end = joints(danceAt(cues, i, beat))
      const start = joints(danceAt(cues, i + 1, beat))
      const after = joints(danceAt(cues, i + 1, beat + dt / period))
      for (const [j, point] of end.entries()) {
        const why = song.title + ' / ' + beat + ' / ' + j
        assert.ok(distance(point, start[j]) < 1e-6, why)
        const delta = (['x', 'y', 'z'] as const).map(
          (k) => point[k]! - before[j][k]! - (after[j][k]! - start[j][k]!),
        )
        assert.ok(Math.hypot(...delta) / dt / 60 < 0.05, why)
      }
    }
  }
})

test('The two lead tracks turn smoothly, including the instant the visor faces away', () => {
  for (const song of songs.filter(({ id }) => id === 1 || id === 51)) {
    const cues = chart(song)
    let previous: Pose | undefined
    for (const [i, cue] of cues.entries()) {
      const frames = Math.ceil(cue.period * cue.span * 60)
      for (let frame = 1; frame <= frames; frame++) {
        const beat = cue.beat - cue.span * (1 - frame / frames)
        const pose = danceAt(cues, i, beat)
        if (previous) {
          for (const key of ['face', 'chest', 'hips'] as const) {
            const delta = pose.details![key] - previous.details![key]
            const degrees = (Math.acos(Math.cos(delta)) * 180) / Math.PI
            assert.ok(degrees < 9, song.title + ' / ' + cue.step + ' / ' + key)
          }
        }
        previous = pose
      }
    }
  }
})

test('Knees stay smooth when a jump lands into a side turn', () => {
  let landings = 0
  for (const song of songs) {
    const cues = chart(song)
    for (const [i, cue] of cues.entries()) {
      if (cues[i - 1]?.foot !== 'jump' || cue.foot !== 'turn') continue
      landings++
      const frames = Math.ceil(cue.period * cue.span * 60)
      const poses = Array.from({ length: frames + 1 }, (_, f) =>
        danceAt(cues, i, cue.beat - cue.span * (1 - f / frames)),
      )
      for (const leg of ['leftLeg', 'rightLeg'] as const) {
        for (let f = 1; f < frames; f++) {
          const a = poses[f - 1][leg][1]
          const b = poses[f][leg][1]
          const c = poses[f + 1][leg][1]
          const delta = (['x', 'y', 'z'] as const).map((k) => a[k]! + c[k]! - 2 * b[k]!)
          assert.ok(Math.hypot(...delta) < 8, song.title + ' / ' + cue.beat + ' / ' + leg)
        }
      }
    }
  }
  assert.ok(landings > 0)
})

test('Both knees bend out toward the planted toes as the hips lower', () => {
  const tall = target('open')
  for (const step of ['low', 'down'] as const) {
    const pose = target(step)
    for (const side of ['left', 'right'] as const) {
      const leg = side === 'left' ? 'leftLeg' : 'rightLeg'
      const [hip, knee] = pose[leg]
      const foot = pose.details![side].shoe.contact
      assert.ok(hip.y > tall[leg][0].y + 20)
      assert.ok(Math.abs(knee.x - foot.x) < Math.abs(tall[leg][1].x - foot.x))
      assert.deepEqual(foot, tall.details![side].shoe.contact)
    }
  }
})

test('Planted feet stay in place and bones retain length across all 20 dances', () => {
  for (const song of songs) {
    const cues = chart(song)
    let prev: Pose | undefined
    for (const [i, cue] of cues.entries()) {
      const last = cues[i - 1]
      const flight = [last?.foot, cue.foot].some((f) => f === 'jump' || f === 'skip')
      for (let frame = 0; frame <= 24; frame++) {
        const beat = cue.beat - cue.span * (1 - frame / 24)
        const p = danceAt(cues, i, beat)
        const why = song.title + ' / ' + cue.step + ' / ' + frame
        if (!flight)
          assert.ok(
            Math.max(p.details!.left.shoe.contact.y, p.details!.right.shoe.contact.y) > -1e-6,
            why,
          )
        for (const side of ['left', 'right'] as const) {
          const [hip, knee, ankle] = p[side === 'left' ? 'leftLeg' : 'rightLeg']
          const [shoulder, elbow, wrist] = p[side === 'left' ? 'leftArm' : 'rightArm']
          assert.ok(Math.abs(distance(hip, knee) - 113) < 1e-6, why)
          assert.ok(Math.abs(distance(knee, ankle) - 113) < 1e-6, why)
          assert.ok(Math.abs(distance(shoulder, elbow) - 77) < 1e-6, why)
          assert.ok(Math.abs(distance(elbow, wrist) - 72) < 1e-6, why)
          const contact = p.details![side].shoe.contact
          const prior = prev?.details![side].shoe.contact
          assert.ok(contact.y <= 1e-6, why)
          if (prior && Math.min(contact.y, prior.y) > -1e-6)
            assert.ok(distance(contact, prior) < 1e-5, why)
        }
        prev = p
      }
    }
  }
})

test('A heel curl lifts the foot behind the knee and face framing leaves the eyes clear', () => {
  for (const side of ['L', 'R'] as const) {
    const pose = target(`${side}hook`)
    const [hip, knee, heel] = side === 'L' ? pose.leftLeg : pose.rightLeg
    assert.ok(knee.y > hip.y + 80)
    assert.ok(heel.y < knee.y && heel.z! < knee.z! - 55)
    assert.ok(Math.abs(heel.x - knee.x) > 60)
    for (const move of ['frame', 'vogue'] as const) {
      const frame = target(`${side}${move}`)
      for (const arm of [frame.leftArm, frame.rightArm]) {
        for (const joint of arm.slice(1)) {
          assert.ok(Math.hypot(frame.head.x - joint.x, frame.head.y - joint.y) > 60)
        }
      }
    }
  }
})

test('Left and right turns pivot on the supporting toe and finish facing forward', () => {
  const cues = chart(songs[0])
  for (const side of ['L', 'R']) {
    const i = cues.findIndex((c) => c.step === side + 'spin')
    const cue = cues[i]
    const support = side === 'L' ? 'right' : 'left'
    const anchor = cue.pose.details![support].shoe.contact
    const direction = side === 'L' ? -1 : 1
    let angle = 0,
      back = false
    for (let j = 0; j <= 100; j++) {
      const p = danceAt(cues, i, cue.beat - cue.span * (1 - j / 100))
      const { hips, chest } = p.details!
      if (Math.cos(chest) < -0.95) back = true
      assert.ok(distance(p.details![support].shoe.contact, anchor) < 1e-6)
      if (j > 30 && j < 70) assert.ok(hips * direction > angle)
      angle = hips * direction
    }
    assert.ok(back && Math.abs(angle - Math.PI * 2) < 1e-6)
    assert.ok(target(side === 'L' ? 'Lturn' : 'Rturn').details!.face * direction > 1.3)
  }
})

test('Scoring distinguishes a full turn or jump from holding the finishing pose', () => {
  const cues = chart(songs[0])
  for (const step of ['Rspin', 'Lspin', 'jump', 'Lrope', 'Rrope']) {
    const i = cues.findIndex((c) => c.step === step)
    const cue = cues[i]
    const exact = new Judge([cue])
    const held = new Judge([cue])
    const forgiving = new Judge([cue], 'relaxed')
    for (let j = 0; j <= 48; j++) {
      const beat = cue.beat - cue.span * (1 - j / 48)
      const t = cue.time + (beat - cue.beat) * cue.period
      exact.sample(t, danceAt(cues, i, beat))
      held.sample(t, cue.pose)
      forgiving.sample(t, cue.pose)
    }
    for (const judge of [exact, held, forgiving]) judge.advance(Infinity)
    assert.equal(exact.score, 10000, step)
    assert.ok(held.score < forgiving.score && forgiving.score < 9000, step)
    assert.match(held.hits[0].hint, /转一圈|轻跳/)
  }
})

test('Mirrored finger and toe directions only affect strict scores with confident landmarks', () => {
  const goal = target('Lknee')
  const marks = Array.from({ length: 33 }, () => ({ x: 0, y: 0, visibility: 1 }))
  function mark(i: number, x: number, y: number) {
    marks[i] = { x: 0.5 - x / 1280, y: 0.9 + y / 720, visibility: 1 }
  }
  for (const [i, part] of parts.entries()) {
    goal[part].forEach((p, j) => mark([11, 12, 23, 24][i] + 2 * j, p.x, p.y))
  }
  const foot = goal.leftLeg[2]
  for (const flip of [-1, 1]) {
    for (const [side, arm] of [goal.leftArm, goal.rightArm].entries()) {
      const hand = arm[2]
      const inward = side === 0 ? flip : -flip
      mark(17 + side, hand.x - 11 * inward, hand.y - 27)
      mark(19 + side, hand.x + 11 * inward, hand.y - 27)
      mark(21 + side, hand.x + 16 * inward, hand.y - 15)
    }
    mark(29, foot.x + 9, foot.y)
    mark(31, foot.x - 22, foot.y + flip * 25)
    const body = readBody(marks, 1280, 720)!
    assert.deepEqual(body.palms, [flip, flip])
    assert.equal(Math.sign(body.toes![0]), flip)
    const strict = compare(body, goal)
    assert.equal(strict[0], flip > 0 ? 1 : 0.88)
    assert.equal(strict[1], flip > 0 ? 1 : 0.88)
    assert.equal(strict[2], flip > 0 ? 1 : 0.8)
    assert.deepEqual(compare(body, goal, 'relaxed'), [1, 1, 1, 1, 1])
    marks[19].visibility = marks[20].visibility = marks[31].visibility = 0.2
    assert.deepEqual(compare(readBody(marks, 1280, 720)!, goal), [1, 1, 1, 1, 1])
  }
  assert.equal(target('star').details!.right.glove.hand, 'back')
  assert.ok(target('Lheel').details!.left.shoe.pitch < 0)
  const cross = target('cross')
  for (const [i, part] of parts.entries()) {
    cross[part].forEach((p, j) => mark([11, 12, 23, 24][i] + 2 * j, p.x, p.y))
  }
  for (const [side, arm] of [cross.leftArm, cross.rightArm].entries()) {
    const p = arm[2]
    mark(17 + side, p.x - 10, p.y - 22)
    mark(19 + side, p.x + 10, p.y - 22)
    mark(21 + side, p.x + 12, p.y - 14)
  }
  assert.deepEqual(readBody(marks, 1280, 720)!.palms, [0, 0])
})
