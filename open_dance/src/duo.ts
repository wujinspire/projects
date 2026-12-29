import { clamp } from './dance'
import { t } from './i18n'
import {
  distinctJoints,
  empty,
  guidance,
  handsUp,
  readBody,
  solo,
  visible,
  visibleTorso,
} from './score'
import type { Mark, PlayerMode, Players, Scoring } from './score'

function twoBodies([a, b]: Players) {
  if (!a.body || !b.body || a.x === undefined || b.x === undefined) return false
  return a.x < 0.5 && b.x >= 0.5 && b.x - a.x >= 0.18
}

export function canJoin(players: Players) {
  if (!twoBodies(players)) return false
  const heights = players.map(({ body }) => {
    const { leftLeg, rightLeg, leftArm, rightArm } = body!
    return leftLeg[0].y + rightLeg[0].y - leftArm[0].y - rightArm[0].y
  })
  if (Math.min(...heights) < Math.max(...heights) * 0.45) return false
  return players.every(({ body, face }) => {
    const { leftArm, rightArm } = body!
    return face || (visible(leftArm) && visible(rightArm) && leftArm[0].x < rightArm[0].x)
  })
}

const maxGap = 450

export function confirmedCount(players: Players, duo: boolean) {
  const count = players.filter((p) => p.body).length
  return count === (duo ? 2 : 1) ? count : undefined
}

export class AutoDuo {
  private since = 0
  private last = -Infinity
  private samples = 0
  private confirmed = false

  observe(players: Players, now: number) {
    if (now - this.last > maxGap) {
      this.samples = 0
      this.confirmed = false
    }
    const present = this.confirmed ? twoBodies(players) : canJoin(players)
    if (!present) {
      this.samples = 0
      return this.confirmed
    }
    if (!this.samples) this.since = now
    this.last = now
    this.samples++
    if (this.samples >= 5 && now - this.since >= 800) this.confirmed = true
    return this.confirmed
  }

  canStart(players: Players, now: number) {
    return this.confirmed && now - this.last <= maxGap && twoBodies(players)
  }
}

export function cameraHint(players: Players, mode: PlayerMode) {
  if (mode === 'duo') return pairHint(players)
  if (mode === 'auto' && players.every((p) => p.body)) {
    return canJoin(players)
      ? t('Checking for two dancers…', '正在确认双人…')
      : t('Stand apart or choose Duo', '两人请分开站，或点「双人」')
  }
  if (mode === 'auto' && players.every((p) => p.face))
    return t('Both step back or choose Duo', '两人请退后，或点「双人」')
  const frame = solo(players)
  return guidance(frame.body, frame.face)
}

export function startPrompt(players: Players, mode: PlayerMode, scoring: Scoring) {
  if (mode !== 'duo') return t('Raise both hands for 1 second to start', '双手举高 1 秒，自动开跳')
  const [a, b] = players.map((p) => handsUp(p.body, scoring === 'relaxed'))
  if (a !== b)
    return a
      ? t('P2, raise both hands', 'P2 也请举高双手')
      : t('P1, raise both hands', 'P1 也请举高双手')
  return t('Both raise your hands for 1 second', '一起举高双手 1 秒')
}

export function pairHint([a, b]: Players) {
  if (!a.body && !b.body)
    return a.face || b.face
      ? t('Step back so both dancers are in view', '退后，让两人全身入镜')
      : t('Stand side by side', '两人分站画面左右')
  if (!a.body)
    return a.face
      ? t('P1, step back to show shoulders and hips', 'P1 退后，露出肩和腰')
      : t('P1, stand on the left', 'P1 请站到画面左侧')
  if (!b.body)
    return b.face
      ? t('P2, step back to show shoulders and hips', 'P2 退后，露出肩和腰')
      : t('P2, stand on the right', 'P2 请站到画面右侧')
  if (Math.abs(a.x! - b.x!) < 0.18) return t('Stand a little farther apart', '两人再分开一点')
  const first = guidance(a.body)
  const second = guidance(b.body)
  if (first === second) return first
  if (first) return 'P1 · ' + first
  return 'P2 · ' + second
}

export function candidate(marks: Mark[], width: number, height: number) {
  const body = readBody(marks, width, height)
  if (!body) return null
  const [a, b, c, d] = [marks[11], marks[12], marks[23], marks[24]]
  const x = 1 - (visibleTorso(body) ? (a.x + b.x + c.x + d.x) / 4 : (a.x + b.x) / 2)
  const y = (a.y + b.y + c.y + d.y) / 4
  const shift = ((a.x + b.x - c.x - d.x) * width) / 2
  const rise = ((c.y + d.y - a.y - b.y) * height) / 2
  const length = Math.hypot(shift, rise)
  const shoulders = Math.hypot((a.x - b.x) * width, (a.y - b.y) * height)
  // Reject collapsed torsos inferred from close-ups of a head and shoulders.
  if (rise < Math.abs(shift) || shoulders > length * 1.25) return null
  const quality = marks.reduce((sum, mark) => sum + (mark.visibility ?? 1), 0)
  const eyes = [marks[2], marks[5]]
  const mouth = [marks[9], marks[10]]
  return { body, x, y, size: length / width, quality, nose: marks[0], eyes, mouth }
}

export type Candidate = NonNullable<ReturnType<typeof candidate>>

export function distinct(poses: (Candidate | null)[]) {
  const found: Candidate[] = []
  for (const pose of poses) {
    if (!pose) continue
    const duplicate = found.findIndex((p) => {
      const space = Math.max(0.085, Math.min(p.size, pose.size) * 0.52)
      const noseGap = Math.hypot(p.nose.x - pose.nose.x, p.nose.y - pose.nose.y)
      return noseGap < space || (Math.abs(p.x - pose.x) < space && Math.abs(p.y - pose.y) < 0.16)
    })
    if (duplicate < 0) found.push(pose)
    else if (found[duplicate].quality < pose.quality) found[duplicate] = pose
  }
  return found
    .sort((a, b) => b.quality - a.quality)
    .slice(0, 2)
    .sort((a, b) => a.x - b.x)
}

type Position = { x: number; speed: number; time: number; samples: number }
const confirmFrames = 3
const motionMs = 350
const maxSpeed = 0.0015
const jumpLimit = 0.22
export const rememberMs = 1400

export class Partners {
  private last: [Position?, Position?] = []

  constructor(private readonly purpose: 'score' | 'portrait' = 'score') {}

  place(players: Players, now: number): Players {
    const result: Players = [empty, empty]
    const old = this.last
    const expected = old.map((p) =>
      p && now - p.time < rememberMs ? p.x + p.speed * Math.min(now - p.time, 300) : undefined,
    )
    const left = expected[0] ?? 0.25
    const right = expected[1] ?? 0.75
    const visible = players.filter((p) => p.body && p.x !== undefined)
    if (visible.length === 2) {
      const [a, b] = visible
      const swapped = left > right ? a.x! < b.x! : a.x! > b.x!
      result[0] = swapped ? b : a
      result[1] = swapped ? a : b
      if (Math.abs(a.x! - b.x!) < 0.16) {
        const d1 = Math.abs(result[0].x! - left)
        const d2 = Math.abs(result[1].x! - right)
        if (Math.max(d1, d2) > jumpLimit) result[d1 > d2 ? 0 : 1] = empty
      }
    } else if (visible.length) {
      const player = visible[0]
      const dx = Math.abs(player.x! - left) - Math.abs(player.x! - right)
      if (Math.abs(dx) >= 0.035 || !old[0] || !old[1]) result[dx > 0 ? 1 : 0] = player
    }
    for (const [i, player] of result.entries()) {
      const prev = old[i]
      const x = player.x
      const known = prev && now - prev.time < rememberMs && prev.samples >= confirmFrames
      const face = this.purpose === 'portrait' && player.face
      if (x === undefined || !player.body || (!known && !face && !distinctJoints(player.body))) {
        if (!known) old[i] = undefined
        result[i] = empty
        continue
      }
      const dt = prev ? now - prev.time : 0
      if (known && Math.abs(x - prev.x) > Math.max(jumpLimit, dt * maxSpeed)) {
        result[i] = empty
        continue
      }
      const speed =
        prev && dt > 0 && dt < motionMs
          ? 0.55 * prev.speed + 0.45 * clamp((x - prev.x) / dt, -maxSpeed, maxSpeed)
          : 0
      const samples = prev && dt < rememberMs ? prev.samples + 1 : 1
      old[i] = { x, speed, time: now, samples }
      if (samples < confirmFrames) result[i] = empty
    }
    return result
  }
}
