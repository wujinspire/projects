import { clamp, mid } from './dance'
import type { Body, Cue, Limb, Point, Pose } from './dance'
import { chinese, t } from './i18n'

export type Mark = { x: number; y: number; visibility?: number }
export type Frame = {
  body: Body | null
  face: boolean
  facing: boolean
  faceStatus?: 'loading' | 'unavailable'
  x?: number
  portrait?: { jpeg: string; quality: number }
}
export type Players = [Frame, Frame]
export type PlayerMode = 'auto' | 'solo' | 'duo'
export type Scoring = 'relaxed' | 'strict'
export const scoringNames = { relaxed: t('Relaxed', '宽松'), strict: t('Strict', '严格') }
export const parts = ['leftArm', 'rightArm', 'leftLeg', 'rightLeg'] as const
export const labels = chinese
  ? ['左臂', '右臂', '左腿', '右腿', '躯干']
  : ['Left arm', 'Right arm', 'Left leg', 'Right leg', 'Torso']
export const weights = [30, 30, 15, 15, 10]
export const empty: Frame = { body: null, face: false, facing: false }
export const nobody: Players = [empty, empty]
export const signalTimeoutMs = 1500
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
  if (landmarks.length >= 33) {
    const palm = (side: number) => {
      const wrist = read(15 + side)
      if ((wrist.x - neck.x) * (side ? 1 : -1) < size * 0.08) return 0
      const pinky = read(17 + side)
      const index = read(19 + side)
      const thumb = read(21 + side)
      if ([wrist, pinky, index, thumb].some((p) => p.v < 0.8)) return 0
      const x = (index.x + pinky.x) / 2 - wrist.x
      const y = (index.y + pinky.y) / 2 - wrist.y
      // In mirror coordinates an open palm has its thumb towards the body's midline.
      const cross = (p: Point) => (x * (p.y - pinky.y) - y * (p.x - pinky.x)) * (side ? -1 : 1)
      const area = cross(index)
      if (
        Math.abs(area) < Math.max(10, size * size * 0.0025) ||
        cross(thumb) * Math.sign(area) < Math.abs(area) * 0.45
      )
        return 0
      return Math.sign(area)
    }
    const toe = (side: number) => {
      const heel = read(29 + side)
      const tip = read(31 + side)
      if (Math.min(heel.v, tip.v) < 0.75 || dist(heel, tip) < size * 0.16) return 0
      return (tip.y - heel.y) / size
    }
    return { ...body, palms: [palm(0), palm(1)], toes: [toe(0), toe(1)] }
  }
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
    palms: body.palms,
    toes: body.toes,
    leftArm: limb(body.leftArm),
    rightArm: limb(body.rightArm),
    leftLeg: limb(body.leftLeg),
    rightLeg: limb(body.rightLeg),
    head: { x: shoulder.x + Math.sin(tilt) * 59, y: shoulder.y - 60, v: 1 },
    tilt,
  }
}

export function guidance(body: Body | null, face = false) {
  if (!body)
    return face
      ? t('Step back to show your shoulders and hips', '退后，让肩膀和腰入镜')
      : t('Step into view from head to toe', '请站到镜头前，让全身入镜')
  const [left, right, leftLeg, rightLeg] = parts.map((key) => visible(body[key]))
  if (!leftLeg || !rightLeg) {
    const feet = leftLeg
      ? t('your right foot', '右脚')
      : rightLeg
        ? t('your left foot', '左脚')
        : t('both feet', '双脚')
    return t('Step back to show ' + feet, '退后一点，让' + feet + '入镜')
  }
  if (!left || !right) {
    const hands = left
      ? t('your right arm', '右臂')
      : right
        ? t('your left arm', '左臂')
        : t('both arms', '双臂')
    return t('Keep ' + hands + ' in view', '让' + hands + '完整入镜')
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

function detailHint(user: Body, goal: Body, part: number) {
  const side = part % 2
  const detail = (goal as Pose).details?.[side ? 'right' : 'left']
  if (!detail) return ''
  const direction = side ? 'right' : 'left'
  if (part < 2) {
    const { hand, roll } = detail.glove
    if ((hand === 'palm' || hand === 'back') && (user.palms?.[side] ?? 0) * roll < 0)
      return t(
        'Turn your ' + direction + ' palm ' + (roll > 0 ? 'forward' : 'back'),
        (side ? '右手' : '左手') + (roll > 0 ? '掌心向前' : '手背向前'),
      )
  } else {
    const { pitch } = detail.shoe
    const measured = user.toes?.[side] ?? 0
    if (Math.abs(pitch) > 0.32 && measured * Math.sign(pitch) < -0.1)
      return t(
        (pitch > 0 ? 'Point your ' : 'Flex your ') + direction + ' foot',
        (side ? '右脚' : '左脚') + (pitch > 0 ? '绷脚尖' : '勾脚尖'),
      )
  }
  return ''
}

export function compare(user: Body, goal: Body, scoring: Scoring = 'strict') {
  const [hip, neck] = torso(user)
  const size = dist(hip, neck)
  const relaxed = scoring === 'relaxed'
  const scores = parts.map((part, i) => limbScore(user[part], goal[part], i > 1, size, relaxed))
  if (!relaxed && (user.palms || user.toes)) {
    for (let i = 0; i < 4; i++) if (detailHint(user, goal, i)) scores[i] *= i < 2 ? 0.88 : 0.8
  }
  if (tracked(user.leftLeg, size) && tracked(user.rightLeg, size)) {
    const lift = (body: Body) => (body.leftLeg[2].y - body.rightLeg[2].y) / dist(...torso(body))
    const difference = Math.abs(lift(user) - lift(goal))
    const loss = clamp((difference - (relaxed ? 0.26 : 0.14)) / 0.64)
    for (const i of [2, 3]) scores[i] *= 1 - loss * (relaxed ? 0.21 : 0.42)
  }
  const lean = gap(angle(hip, neck), angle(...torso(goal)))
  const alignment = 1 - clamp(relaxed ? (lean - 0.17) / 0.68 : (lean - 0.085) / 0.45)
  scores.push(visibleTorso(user) ? alignment : 0)
  return scores
}

function adjustment(user: Body, goal: Body, index: number, relaxed: boolean) {
  if (index === 4) {
    const lean = angle(...torso(goal)) - angle(...torso(user))
    return lean < 0
      ? t('Lean a little left', '身体向左倾一点')
      : t('Lean a little right', '身体向右倾一点')
  }
  const limb = parts[index]
  const label = labels[index].toLowerCase()
  if (!tracked(user[limb], dist(...torso(user))))
    return t('Keep your ' + label + ' in view', '让' + label + '完整入镜')
  const detail = !relaxed && detailHint(user, goal, index)
  if (detail) return detail
  const [a, b] = directions(user[limb])
  const [c, d] = directions(goal[limb])
  const bend = gap(a, b) - gap(c, d)
  if (bend > 0.45) return t('Straighten your ' + label, label + '再伸直一点')
  if (bend < -0.45) return t('Bend your ' + label, label + '再弯一点')
  const dx = Math.cos(c) + Math.cos(d) - Math.cos(a) - Math.cos(b)
  const dy = Math.sin(c) + Math.sin(d) - Math.sin(a) - Math.sin(b)
  if (Math.hypot(dx, dy) < 0.2) return t('Adjust your ' + label, '调整' + label + '方向')
  if (Math.abs(dy) >= Math.abs(dx))
    return t(
      (dy < 0 ? 'Raise your ' : 'Lower your ') + label,
      label + (dy < 0 ? '抬高一点' : '放低一点'),
    )
  return t(
    'Move your ' + label + (dx < 0 ? ' left' : ' right'),
    label + (dx < 0 ? '往左一点' : '往右一点'),
  )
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
      expected += Math.max(0, change - 0.12)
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

// Only weigh a movement path if the camera saw enough of the approach to this beat.
class Approach {
  private samples = 0
  private ground = -Infinity
  private highest = 0
  private narrowest = Infinity
  private last = -Infinity

  observe(body: Body, cue: Cue, delta: number) {
    const { foot } = cue
    const spin = foot === 'spin'
    const turn = foot === 'turn'
    if (!turn && !spin && foot !== 'jump' && foot !== 'skip') return
    if (delta < -cue.span * cue.period * 0.85 || !visibleTorso(body)) return
    const size = dist(...torso(body))
    if (size < 1) return
    if (delta - this.last > 0.28) {
      this.samples = 0
      this.ground = -Infinity
    }
    this.last = delta
    if (spin || turn) {
      const width = (body.rightArm[0].x - body.leftArm[0].x) / size
      this.narrowest = Math.min(this.narrowest, width)
      this.samples++
      if (this.samples >= 5 && this.narrowest > 0.42)
        return spin
          ? t('Pull your arms in, spin once and freeze', '收臂转一圈再定格')
          : t('Turn shoulders and toes together', '肩膀和脚尖一起转向侧面')
    } else if (visible(body.leftLeg) && visible(body.rightLeg)) {
      const low = Math.max(body.leftLeg[2].y, body.rightLeg[2].y)
      if (delta < -0.22) {
        this.ground = Math.max(this.ground, low)
        this.samples++
      }
      if (delta >= -windowLimit && this.samples >= 3) {
        this.highest = Math.max(this.highest, (this.ground - low) / size)
        if (this.highest < (foot === 'jump' ? 0.14 : 0.07))
          return foot === 'jump'
            ? t('Bend your knees and hop gently', '先屈膝，再双脚轻跳')
            : t('Hop from foot to foot', '左右换脚轻跳')
      }
    }
  }
}

export class Judge {
  readonly cues: Cue[]
  readonly hits: Hit[] = []
  private best: Hit | null = null
  private previous: Body | null = null
  private approach = new Approach()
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
    if (!body || !cue) return
    const delta = adjusted - cue.time
    const missingAction = this.approach.observe(body, cue, delta)
    if (adjusted < cue.time - windowLimit) return
    const relaxed = this.scoring === 'relaxed'
    const values = compare(body, cue.pose, this.scoring)
    const shape = values.reduce((total, v, i) => total + v * weights[i], 0)
    const offset = Math.abs(delta - 0.04)
    const rhythm = relaxed
      ? 1 - 0.25 * clamp((offset - 0.15) / 0.19)
      : 1 - 0.45 * clamp((offset - 0.085) / 0.215)
    const last = this.cues[index - 1]
    let motion = 1
    // A late hold on a syncopated beat can fall inside the next beat's early window.
    if (last && delta < 0 && compare(body, last.pose).every((v) => v === 1)) return
    if (this.previous && last && last.step !== cue.step) {
      motion = movement(this.previous, body, last.pose, cue.pose)
      if (relaxed) motion = clamp(motion * 1.45)
    }
    if (missingAction) motion *= relaxed ? 0.89 : 0.66
    const score = Math.round(shape * rhythm * motion)
    if (this.best && score < this.best.score) return
    if (this.best?.score === score && Math.abs(delta) >= Math.abs(this.best.delta)) return
    let hint = guidance(body)
    if (!hint && score < 90) {
      if (motion < Math.min(rhythm, shape / 100))
        hint = missingAction || t('Change moves on the beat', '换个动作，跟上节奏')
      else if (rhythm < shape / 100)
        hint = delta > 0 ? t('A little earlier', '再早一点') : t('A little later', '再慢一点')
      else {
        const losses = values.map((value, i) => (1 - value) * weights[i])
        const worst = Math.max(...losses)
        const part = losses.findIndex((loss) => worst - loss < 1e-6)
        hint = adjustment(body, cue.pose, part, relaxed)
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
        hint: t('No movement detected', '没有捕捉到动作'),
      }
      if (this.bestBody) hit.pose = reviewPose(this.bestBody, this.cues[index].pose)
      this.hits.push(hit)
      this.sum += hit.score
      this.combo = hit.score >= 52 ? this.combo + 1 : 0
      this.longest = Math.max(this.longest, this.combo)
      this.previous = this.bestBody
      this.approach = new Approach()
      this.bestBody = null
      this.best = null
    }
  }
}
