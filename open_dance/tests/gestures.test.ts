import assert from 'node:assert/strict'
import test from 'node:test'

import { target } from '../src/dance'
import { BreakGestures, Countdown, crossed } from '../src/gestures'
import { RoundPortraits, withoutPhoto } from '../src/portraits'
import { empty } from '../src/score'
import type { Frame, Players } from '../src/score'

function hand(x: number, right: boolean): Frame {
  const body = target('rest')
  const arm = right ? body.rightArm : body.leftArm
  arm[1].y -= 85
  arm[2].y = arm[0].y - 90
  arm[2].x = x
  return { body, face: true, facing: true, x: right ? 0.74 : 0.22 }
}

test('An X requires two visible wrists crossed above the elbows for a sustained hold', () => {
  const gesture = new BreakGestures()
  const b = target('cross')
  for (const arm of [b.leftArm, b.rightArm]) arm[2].y = arm[0].y
  assert.equal(crossed(b), true)
  const actors: Players = [empty, { body: b, face: true, facing: true, x: 0.7 }]
  for (let ms = 100; ms <= 700; ms += 100)
    assert.equal(gesture.observe(actors, true, ms), undefined)
  assert.equal(gesture.observe(actors, true, 800), 'hold')
  assert.equal(gesture.observe(actors, true, 900), undefined)
  b.leftArm[2].v = 0
  assert.equal(crossed(b), false)
})

test('Either player and either waving direction skip once, small and single sweeps do not', () => {
  for (const right of [true, false])
    for (const sign of [-1, 1]) {
      const gestures = new BreakGestures()
      const send = (x: number, ms: number) => {
        const h = hand(x * sign, right)
        return gestures.observe(right ? [empty, h] : [h, empty], true, ms)
      }
      for (let i = 1; i < 9; i++) assert.equal(send(i % 2 ? 5 : 10, 100 * i), undefined)
      assert.equal(send(110, 1000), undefined)
      assert.equal(send(135, 1100), undefined)
      assert.equal(send(-4, 1250), 'next')
      assert.equal(send(130, 1400), undefined)
      assert.equal(send(-4, 1580), undefined)
    }
})

test('Wrist jitter with both hands near or above the shoulders cannot skip the opening', () => {
  for (const duo of [false, true]) {
    const gestures = new BreakGestures()
    for (const [i, x] of [0, 96, 0, 0, 0, 96, 0].entries()) {
      const frame = hand(x, false)
      const other = frame.body!.rightArm
      other[2].y = other[0].y - 9
      const pair: Players = duo ? [{ ...empty, body: target('raise') }, frame] : [frame, empty]
      assert.equal(gestures.observe(pair, duo, 100 + i * 90), undefined)
    }
  }
})

test('Separate wrist detections during setup cannot combine into a skip', () => {
  for (const interruption of ['open', 'raise', 'cross', 'missing', 'duo'] as const) {
    const gestures = new BreakGestures()
    for (const [i, x] of [10, 50, 90, 110].entries())
      assert.equal(gestures.observe([hand(x, false), empty], false, 100 + i * 100), undefined)
    const duo = interruption === 'duo'
    const player =
      interruption === 'missing' ? empty : { ...empty, body: target(duo ? 'open' : interruption) }
    assert.equal(gestures.observe([player, empty], duo, 500), undefined)
    assert.equal(gestures.observe([hand(0, false), empty], duo, 600), undefined)
  }
})

test('Tilting the phone or swaying sideways does not mask a small deliberate wave', () => {
  for (const tilt of [-0.25, 0, 0.25])
    for (const right of [false, true]) {
      const gestures = new BreakGestures()
      const signals = []
      const samples = [31, 30, 33, 29, 32, 30, 21, 42, 20, 41, 21]
      for (const [i, x] of samples.entries()) {
        const frame = hand(0, right)
        const body = frame.body!
        const arm = right ? body.rightArm : body.leftArm
        arm[2].x = arm[0].x + (right ? 1 : -1) * x * 1.32
        arm[2].y = arm[0].y - 31
        arm[1].y = arm[0].y + 25
        for (const limb of [body.leftArm, body.rightArm, body.leftLeg, body.rightLeg]) {
          for (const p of limb) {
            const { x, y } = p
            p.x = x * Math.cos(tilt) - y * Math.sin(tilt) + 65 * Math.cos(i * 2)
            p.y = y * Math.cos(tilt) + x * Math.sin(tilt)
          }
        }
        if (gestures.observe([frame, empty], false, 100 + i * 120) === 'next') signals.push(i)
      }
      assert.deepEqual(signals, [9])
    }
})

test('Portraits follow confirmed seats, are absent from pose packets, and stay out of scoring', () => {
  const portraits = new RoundPortraits()
  const create = (x: number, i: number): Frame => ({
    x,
    body: target('open'),
    face: true,
    facing: true,
    portrait: { jpeg: 'data:image/jpeg;base64,/9j/' + i + 'AAA', quality: 0.84 },
  })
  const a = create(0.25, 1),
    b = create(0.75, 2)
  const pair: Players = [a, b]
  portraits.observe(pair, true, 100)
  assert.deepEqual(portraits.results(true), ['', ''])
  portraits.observe(pair, true, 200)
  portraits.observe(pair, true, 300)
  portraits.observe([b, a], true, 400)
  assert.deepEqual(portraits.results(true), [a.portrait!.jpeg, b.portrait!.jpeg])
  assert.ok(!JSON.stringify(withoutPhoto(a)).includes('jpeg'))
  assert.deepEqual(new RoundPortraits().results(false), [''])
})

test('A lone face can supply a thumbnail without a scoring pose or a second player', () => {
  const portraits = new RoundPortraits()
  const jpeg = 'data:image/jpeg;base64,/9j/1AAA'
  const closeUp = { ...empty, face: true, portrait: { jpeg, quality: 0.8 } }
  portraits.observe([empty, closeUp], false, 100)
  portraits.observe([empty, empty], false, 500)
  assert.deepEqual(portraits.results(false), [jpeg])
  const pose = { ...empty, body: target('open'), portrait: { jpeg: jpeg + 'AAAA', quality: 0.3 } }
  portraits.observe([pose, empty], false, 1800)
  portraits.observe([empty, closeUp], false, 2200)
  assert.deepEqual(portraits.results(false), [pose.portrait.jpeg])
  portraits.observe([empty, closeUp], true, 2300)
  assert.deepEqual(portraits.results(true), ['', ''])
})

test('A pair can turn away after the first photo while the seats are still being confirmed', () => {
  const photos = ['data:image/jpeg;base64,/9j/1AAA', 'data:image/jpeg;base64,/9j/2AAA']
  const pair: Players = [hand(0, false), hand(0, true)]
  const seen = pair.map((frame, i) => ({
    ...frame,
    portrait: { jpeg: photos[i], quality: 0.8 },
  })) as Players
  for (const auto of [true, false]) {
    const shots = new RoundPortraits()
    shots.observe(seen, !auto, 100)
    for (let ms = 300; ms <= 1100; ms += 200) shots.observe(pair, !auto, ms)
    shots.observe(pair, true, 1300)
    shots.observe([empty, empty], true, 1500)
    assert.deepEqual(shots.results(true), photos)
  }
  for (const event of ['left', 'moved', 'stale']) {
    const shots = new RoundPortraits()
    shots.observe(seen, false, 100)
    if (event === 'left') shots.observe([empty, empty], false, 300)
    const current: Players =
      event === 'moved'
        ? [
            { ...pair[0], x: 0.41 },
            { ...pair[1], x: 0.59 },
          ]
        : pair
    const start = event === 'stale' ? 3000 : 500
    for (let i = 0; i < 5; i++) shots.observe(current, true, start + i * 100)
    assert.deepEqual(shots.results(true), ['', ''])
  }
})

test('The opening countdown waits for consecutive frames and resets after losing a dancer', () => {
  const timer = new Countdown(3)
  for (let i = 0; i < 15; i++) timer.observe(true, 100 + 100 * i)
  assert.equal(timer.observe(false, 1600), 3)
  assert.equal(timer.observe(true, 1700), 3)
  assert.equal(timer.observe(true, 3000), 3)
  for (let i = 1; i < 30; i++) assert.ok(timer.observe(true, 3000 + 100 * i) > 0)
  assert.equal(timer.observe(true, 6000), 0)
})
