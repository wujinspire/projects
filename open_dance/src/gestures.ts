import { mid } from './dance'
import type { Body } from './dance'
import { handsUp, solo, visible } from './score'
import type { Players } from './score'

export const restSeconds = 10

export function restLabel(seconds = restSeconds, hold = false) {
  return hold ? '连播已暂停' : seconds + ' 秒后自动播放下一首'
}

function torso(b: Body) {
  const shoulders = mid(b.leftArm[0], b.rightArm[0])
  const hips = mid(b.leftLeg[0], b.rightLeg[0])
  const dx = hips.x - shoulders.x
  const dy = hips.y - shoulders.y
  return { shoulders, size: Math.hypot(dx, dy), dx, dy }
}

export function crossed(b: Body) {
  const { leftArm: left, rightArm: right } = b
  if (!visible(left) || !visible(right)) return false
  const { size, shoulders } = torso(b)
  if (size < 1 || right[0].x - left[0].x < size * 0.22) return false
  return (
    left[1].x < right[1].x &&
    left[2].x > shoulders.x + 0.045 * size &&
    right[2].x < shoulders.x - 0.045 * size &&
    [left, right].every(
      ([, elbow, hand]) =>
        hand.y < elbow.y - size * 0.1 && Math.abs(hand.y - shoulders.y) < size * 0.56,
    )
  )
}

class Wave {
  private start = 0
  private at = 0
  private samples = 0
  private low = 0
  private high = 0
  private direction = 0
  private swings = 0
  private wide = false

  clear() {
    this.at = 0
  }

  observe(x: number, now: number) {
    if (!this.at || now - this.at > 400 || now - this.start > 1650) {
      this.start = now
      this.low = this.high = x
      this.direction = this.swings = 0
      this.samples = 0
      this.wide = false
    }
    this.at = now
    this.samples++
    const amplitude = 0.14
    const reversal =
      this.direction > 0
        ? x < this.high - amplitude
        : this.direction < 0 && x > this.low + amplitude
    if (reversal) {
      this.swings++
      this.wide = this.high - this.low >= 0.36
      if (this.direction > 0) this.low = x
      else this.high = x
      this.direction = -this.direction
    }
    this.low = Math.min(this.low, x)
    this.high = Math.max(this.high, x)
    if (!this.direction && this.high - this.low >= amplitude)
      this.direction = x === this.high ? 1 : -1
    return (
      this.samples >= 4 &&
      now - this.start >= 320 &&
      (this.swings >= 2 || (this.wide && this.high - this.low >= 0.36))
    )
  }
}

export class BreakGestures {
  private arms = [new Wave(), new Wave(), new Wave(), new Wave()]
  private crossedSince = [0, 0]
  private last = 0
  private lockedUntil = 0
  private duo = false

  observe(players: Players, duo: boolean, now: number) {
    const dancers = duo ? players : [solo(players)]
    if (now - this.last > 360 || duo !== this.duo) {
      this.crossedSince = [0, 0]
      for (const arm of this.arms) arm.clear()
      this.duo = duo
    }
    this.last = now
    if (now < this.lockedUntil) return
    let next = false
    for (const [i, { body }] of dancers.entries()) {
      const holding = body && crossed(body)
      if (holding) {
        if (!this.crossedSince[i]) this.crossedSince[i] = now
        if (now - this.crossedSince[i] >= 650) {
          this.reset(now)
          return 'hold'
        }
      } else this.crossedSince[i] = 0
      if (!body || holding || handsUp(body, true)) {
        this.arms[i * 2].clear()
        this.arms[i * 2 + 1].clear()
        continue
      }
      const { dx, dy, size } = torso(body)
      for (const [j, arm] of [body.leftArm, body.rightArm].entries()) {
        const wave = this.arms[i * 2 + j]
        const [shoulder, elbow, hand] = arm
        const horizontal = hand.x - shoulder.x
        const vertical = hand.y - shoulder.y
        // Project onto the dancer's axes, so camera roll and stepping sideways cancel out.
        if (
          size < 1 ||
          !visible(arm) ||
          horizontal * dx + vertical * dy > -0.15 * size * size ||
          hand.y > elbow.y - 0.12 * size
        ) {
          wave.clear()
          continue
        }
        const x = (horizontal * dy - vertical * dx) / (size * size)
        if (wave.observe(x, now)) next = true
      }
    }
    if (next) {
      this.reset(now)
      return 'next'
    }
  }

  reset(now: number) {
    this.lockedUntil = now + 1400
    for (const arm of this.arms) arm.clear()
    this.crossedSince = [0, 0]
  }
}

export class Countdown {
  private since = 0
  private last = 0

  constructor(readonly seconds: number) {}

  observe(ready: boolean, now: number) {
    if (!ready || now - this.last > 550) this.since = 0
    this.last = now
    if (!ready) return this.seconds
    if (!this.since) this.since = now
    return Math.max(0, Math.ceil(this.seconds - (now - this.since) / 1000))
  }
}
