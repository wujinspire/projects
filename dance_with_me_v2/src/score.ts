import { clamp, mid } from './dance'
import type { Body, Cue, Limb, Point, Pose } from './dance'

export type Mark = { x: number; y: number; visibility?: number }
export type Frame = {
  body: Body | null
  face: boolean
  facing: boolean
  faceStatus?: 'loading' | 'unavailable'
  x?: number
}
export type Players = [Frame, Frame]
export type PlayerMode = 'auto' | 'solo' | 'duo'
export type Scoring = 'relaxed' | 'strict'
export const scoringNames = { relaxed: '宽松', strict: '严格' }
export const parts = ['leftArm', 'rightArm', 'leftLeg', 'rightLeg'] as const
export const labels = ['左臂', '右臂', '左腿', '右腿', '躯干']
export const weights = [30, 30, 15, 15, 10]
export const empty: Frame = { body: null, face: false, facing: false }
export const nobody: Players = [empty, empty]
export const windowSec = 0.34
// Keep boundary samples inclusive despite floating-point error in latency compensation.
const windowLimit = windowSec + 1e-9

export function pastWindow(time: number, cue: Cue) {
  return time > cue.time + windowLimit
}

export function solo([left, right]: Players) {
  if (!left.body && (right.body || (!left.face && right.face))) return right
  if (left.body && right.body && Math.abs(right.x! - 0.5) < Math.abs(left.x! - 0.5)) return right
  return left
}

export function captureTime(
  audio: Pick<HTMLMediaElement, 'currentTime' | 'playbackRate'>,
  delayMs: number,
) {
  return audio.currentTime - (delayMs * audio.playbackRate) / 1000
}

export function readBody(landmarks: Mark[], width: number, height: number): Body | null {
  if (landmarks.length < 29 || width < 1 || height < 1) return null
  function read(i: number): Point {
    const { x, y, visibility = 1 } = landmarks[i]
    const visible = x >= 0 && x <= 1 && y >= 0 && y <= 1
    return { x: (1 - x) * width, y: y * height, v: visible ? visibility : 0 }
  }
  const limb = (i: number): Limb => [read(i), read(i + 2), read(i + 4)]
  const body = { leftArm: limb(11), rightArm: limb(12), leftLeg: limb(23), rightLeg: limb(24) }
  const [hip, neck] = torso(body)
  const size = dist(hip, neck)
  if (neck.v < 0.5 || !Number.isFinite(size) || size < Math.min(width, height) * 0.07) return null
  if (hip.v < 0.5 && !(tracked(body.leftArm, size) && tracked(body.rightArm, size))) return null
  return body
}

const dist = (a: Point, b: Point) => Math.hypot(b.x - a.x, b.y - a.y)
const angle = (a: Point, b: Point) => Math.atan2(b.y - a.y, b.x - a.x)
const gap = (a: number, b: number) => Math.abs(Math.atan2(Math.sin(a - b), Math.cos(a - b)))
const torso = (b: Body) =>
  [mid(b.leftLeg[0], b.rightLeg[0]), mid(b.leftArm[0], b.rightArm[0])] as const

export const visibleTorso = (body: Body) => torso(body).every((point) => point.v >= 0.5)

export function visible(limb: Limb) {
  return limb.every((p) => p.v >= 0.5 && Number.isFinite(p.x) && Number.isFinite(p.y))
}

function hasLength(limb: Limb, size: number) {
  return dist(limb[0], limb[1]) >= size * 0.1 && dist(limb[1], limb[2]) >= size * 0.1
}

function tracked(limb: Limb, size: number) {
  return visible(limb) && hasLength(limb, size)
}

export function distinctJoints(body: Body) {
  const size = dist(...torso(body))
  return hasLength(body.leftArm, size) && hasLength(body.rightArm, size)
}

export function reviewPose(body: Body, goal: Pose): Pose {
  const [hip, neck] = torso(body)
  const [base, top] = torso(goal)
  const size = dist(hip, neck)
  const scale = dist(base, top) / size
  const project = (p: Point) => ({
    x: base.x + (p.x - hip.x) * scale,
    y: base.y + (p.y - hip.y) * scale,
    v: p.v,
  })
  const limb = (points: Limb): Limb => {
    const [a, b, c] = points
    return [project(a), project(b), { ...project(c), v: tracked(points, size) ? 1 : 0 }]
  }
  const tilt = Math.atan2(neck.x - hip.x, hip.y - neck.y)
  const shoulder = project(neck)
  return {
    leftArm: limb(body.leftArm),
    rightArm: limb(body.rightArm),
    leftLeg: limb(body.leftLeg),
    rightLeg: limb(body.rightLeg),
    head: { x: shoulder.x + Math.sin(tilt) * 59, y: shoulder.y - 60, v: 1 },
    tilt,
  }
}

export function guidance(body: Body | null, face = false) {
  if (!body) return face ? '退后，让肩膀和腰入镜' : '请站到镜头前，让全身入镜'
  const [left, right, leftLeg, rightLeg] = parts.map((key) => visible(body[key]))
  if (!leftLeg || !rightLeg) {
    const feet = leftLeg ? '右脚' : rightLeg ? '左脚' : '双脚'
    return '退后一点，让' + feet + '入镜'
  }
  if (!left || !right) {
    const hands = left ? '右臂' : right ? '左臂' : '双臂'
    return '让' + hands + '完整入镜'
  }
  return ''
}

export function handsUp(body: Body | null, relaxed = false): boolean {
  if (!body || !visible(body.leftArm) || !visible(body.rightArm)) return false
  if (!relaxed && (!visible(body.leftLeg) || !visible(body.rightLeg))) return false
  const [hip, neck] = torso(body)
  const height = dist(hip, neck)
  const left = neck.y - body.leftArm[2].y
  const right = neck.y - body.rightArm[2].y
  return (
    Math.max(left, right) > height * 0.42 &&
    Math.min(left, right) > height * (relaxed ? 0.28 : 0.42)
  )
}

function directions(limb: Limb) {
  return [angle(limb[0], limb[1]), angle(limb[1], limb[2])]
}

function limbScore(user: Limb, goal: Limb, leg: boolean, size: number, relaxed: boolean) {
  if (!tracked(user, size)) return 0
  const [u, v] = directions(user)
  const [a, b] = directions(goal)
  const error = gap(u, a) * 0.45 + gap(v, b) * 0.4 + gap(u - v, a - b) * 0.15
  if (relaxed) return 1 - clamp((error - 0.31) / (leg ? 0.92 : 1.3))
  const tolerance = leg ? 0.58 : 0.91
  return 1 - clamp((error - 0.16) / tolerance)
}

export function compare(user: Body, goal: Body, scoring: Scoring = 'strict') {
  const [hip, neck] = torso(user)
  const size = dist(hip, neck)
  const relaxed = scoring === 'relaxed'
  const scores = parts.map((part, i) => limbScore(user[part], goal[part], i > 1, size, relaxed))
  const lean = gap(angle(hip, neck), angle(...torso(goal)))
  const alignment = 1 - clamp(relaxed ? (lean - 0.17) / 0.68 : (lean - 0.085) / 0.45)
  scores.push(visibleTorso(user) ? alignment : 0)
  return scores
}

function adjustment(user: Body, goal: Body, index: number) {
  if (index === 4) {
    const lean = angle(...torso(goal)) - angle(...torso(user))
    return lean < 0 ? '身体向左倾一点' : '身体向右倾一点'
  }
  const limb = parts[index]
  const label = labels[index]
  if (!tracked(user[limb], dist(...torso(user)))) return '让' + label + '完整入镜'
  const [a, b] = directions(user[limb])
  const [c, d] = directions(goal[limb])
  const bend = gap(a, b) - gap(c, d)
  if (bend > 0.45) return label + '再伸直一点'
  if (bend < -0.45) return label + '再弯一点'
  const dx = Math.cos(c) + Math.cos(d) - Math.cos(a) - Math.cos(b)
  const dy = Math.sin(c) + Math.sin(d) - Math.sin(a) - Math.sin(b)
  if (Math.hypot(dx, dy) < 0.2) return '调整' + label + '方向'
  if (Math.abs(dy) >= Math.abs(dx)) return label + (dy < 0 ? '抬高一点' : '放低一点')
  return label + (dx < 0 ? '往左一点' : '往右一点')
}

function movement(previous: Body, user: Body, from: Body, to: Body) {
  let progress = 0
  let expected = 0
  for (const part of parts) {
    if (!visible(previous[part]) || !visible(user[part])) continue
    const before = directions(previous[part])
    const after = directions(user[part])
    const start = directions(from[part])
    const goal = directions(to[part])
    for (const [i, angle] of goal.entries()) {
      const change = gap(start[i], angle)
      const closer = gap(before[i], angle) - gap(after[i], angle)
      expected += change
      progress += clamp(closer - 0.12, 0, change)
    }
  }
  return clamp(progress / Math.max(0.4, expected * 0.35))
}

export type Hit = {
  index: number
  pose: Pose | null
  score: number
  grade: string
  parts: number[]
  delta: number
  rhythm: number
  motion: number
  hint: string
}

const grade = (value: number) =>
  value >= 90 ? 'PERFECT' : value >= 74 ? 'GREAT' : value >= 52 ? 'GOOD' : 'MISS'

export class Judge {
  readonly cues: Cue[]
  readonly hits: Hit[] = []
  private best: Hit | null = null
  private previous: Body | null = null
  private bestBody: Body | null = null
  private sum = 0
  combo = 0
  longest = 0

  constructor(
    cues: Cue[],
    readonly scoring: Scoring = 'strict',
  ) {
    this.cues = cues
  }

  get score() {
    return Math.round((this.sum * 100) / this.cues.length)
  }

  sample(time: number, body: Body | null, displayDelayMs = 0) {
    const adjusted = time - displayDelayMs / 1000
    this.advance(adjusted)
    const index = this.hits.length
    const cue = this.cues[index]
    if (!body || !cue || adjusted < cue.time - windowLimit) return
    const delta = adjusted - cue.time
    const relaxed = this.scoring === 'relaxed'
    const values = compare(body, cue.pose, this.scoring)
    const shape = values.reduce((total, v, i) => total + v * weights[i], 0)
    const offset = Math.abs(delta - 0.04)
    const rhythm = relaxed
      ? 1 - 0.25 * clamp((offset - 0.15) / 0.19)
      : 1 - 0.45 * clamp((offset - 0.085) / 0.215)
    const last = this.cues[index - 1]
    let motion = 1
    if (this.previous && last && last.step !== cue.step) {
      motion = movement(this.previous, body, last.pose, cue.pose)
      if (relaxed) motion = clamp(motion * 1.45)
    }
    const score = Math.round(shape * rhythm * motion)
    if (this.best && score < this.best.score) return
    if (this.best?.score === score && Math.abs(delta) >= Math.abs(this.best.delta)) return
    let hint = guidance(body)
    if (!hint && score < 90) {
      if (motion < Math.min(rhythm, shape / 100)) hint = '换个动作，跟上节奏'
      else if (rhythm < shape / 100) hint = delta > 0 ? '再早一点' : '再慢一点'
      else {
        const losses = values.map((value, i) => (1 - value) * weights[i])
        hint = adjustment(body, cue.pose, losses.indexOf(Math.max(...losses)))
      }
    }
    this.bestBody = body
    this.best = {
      index,
      score,
      grade: grade(score),
      parts: values,
      delta,
      rhythm,
      motion,
      hint,
      pose: null,
    }
  }

  advance(time: number) {
    while (this.hits.length < this.cues.length) {
      const index = this.hits.length
      if (!pastWindow(time, this.cues[index])) return
      const hit = this.best ?? {
        index,
        pose: null,
        score: 0,
        grade: 'MISS',
        parts: [0, 0, 0, 0, 0],
        delta: 0,
        rhythm: 0,
        motion: 0,
        hint: '没有捕捉到动作',
      }
      if (this.bestBody) hit.pose = reviewPose(this.bestBody, this.cues[index].pose)
      this.hits.push(hit)
      this.sum += hit.score
      this.combo = hit.score >= 52 ? this.combo + 1 : 0
      this.longest = Math.max(this.longest, this.combo)
      this.previous = this.bestBody
      this.bestBody = null
      this.best = null
    }
  }
}
