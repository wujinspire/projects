export type Point = { x: number; y: number; v: number }
export type Side = 'left' | 'right'
export type Limb = [Point, Point, Point]
export type Body = {
  leftArm: Limb
  rightArm: Limb
  leftLeg: Limb
  rightLeg: Limb
}
export type Pose = Body & { head: Point; tilt: number }

type Shape = {
  arms: [number, number, number, number]
  shift: number
  lean: number
  drop: number
  spread: number
  lift: number
  kick: number
}

const moves = {
  rest: ['准备', 14, 7, 14, 7, 0, 0, 4, 58, 0],
  raise: ['举手开场', 156, 174, 156, 174, 0, 0, 0, 48, 0],
  open: ['双臂平展', 90, 90, 90, 90, 0, 0, 12, 90, 0],
  star: ['双臂高举', 135, 142, 135, 142, 0, 0, 0, 82, 0],
  up: ['向上推', 128, 174, 128, 174, 0, 0, 0, 48, 0],
  flex: ['屈肘亮相', 87, 180, 87, 180, 0, 0, 26, 95, 0],
  down: ['下沉外推', 43, 51, 43, 51, 0, 0, 43, 100, 0],
  low: ['半蹲收拳', 58, 214, 58, 214, 0, 0, 48, 100, 0],
  wing: ['展翅下压', 86, 8, 86, 8, 0, 0, 20, 72, 0],
  cross: ['胸前交叉', 21, -113, 21, -113, 0, 0, 14, 43, 0],
  crown: ['头顶合手', 160, 226, 160, 226, 0, 0, 0, 48, 0],
  reach: ['侧伸', 93, 95, 42, -53, -40, -12, 25, 100, 0],
  disco: ['斜上指', 140, 145, 48, -47, -23, 9, 12, 95, 0],
  wave: ['举手摆胯', 98, 173, 43, -45, 33, -11, 19, 89, 0],
  pull: ['拉弓', 90, 96, 72, 231, -31, -5, 23, 100, 0],
  sweep: ['斜下扫', 66, 59, 126, 125, -31, -16, 20, 103, 0],
  push: ['双手侧推', 94, 99, -44, -122, -46, -10, 27, 97, 0],
  sky: ['向上冲拳', 160, 175, 23, 15, 19, 13, 7, 74, 0],
  knee: ['抬膝', 85, 58, 98, 167, 31, -10, 6, 65, -85],
  kick: ['侧踢', 85, 85, 126, 140, 35, 14, 4, 64, -65],
  step: ['侧点步', 35, 40, 58, 207, 34, 9, 14, 97, -12],
  curl: ['提膝收肘', 66, 178, 74, 64, 27, -10, 10, 63, -86],
} as const

type Move = keyof typeof moves
export type Step = Move | `L${Move}` | `R${Move}`
export type Cue = { step: Step; name: string; beat: number; time: number; pose: Pose }
export type Track = {
  id: number
  title: string
  genre: string
  level: number
  bpm: number
  offset: number
  volume: number
  lastBeat: number
  duration: number
  stage: number
  phrases: string[]
}
export const clamp = (n: number, low = 0, high = 1) => Math.max(low, Math.min(n, high))
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t
export const mid = (a: Point, b: Point): Point => ({
  x: (a.x + b.x) / 2,
  y: (a.y + b.y) / 2,
  v: Math.min(a.v, b.v),
})
const rad = Math.PI / 180
const pt = (x: number, y: number): Point => ({ x, y, v: 1 })

function move(step: Step) {
  const side = step[0] === 'L' ? -1 : step[0] === 'R' ? 1 : 0
  const key = (side ? step.slice(1) : step) as Move
  if (!Object.hasOwn(moves, key)) throw new Error('Unknown move ' + key)
  const [label, a, b, c, d, dx, tilt, drop, spread, lift] = moves[key]
  const s = side === 1 ? -1 : 1
  const shape: Shape = {
    arms: s === 1 ? [a, b, c, d] : [c, d, a, b],
    shift: dx * s,
    lean: tilt * s,
    drop,
    spread,
    lift: lift * s,
    kick: key === 'kick' ? -s * 86 : 0,
  }
  return { shape, name: (side === -1 ? '左' : side === 1 ? '右' : '') + label }
}

function arm(shoulder: Point, a: number, b: number): Limb {
  const extend = (p: Point, angle: number, length: number) =>
    pt(p.x + length * Math.sin(angle * rad), p.y + length * Math.cos(angle * rad))
  const elbow = extend(shoulder, a, 77)
  return [shoulder, elbow, extend(elbow, b, 72)]
}

function rig(shape: Shape): Pose {
  const { shift, lean, drop, spread, lift, arms } = shape
  const tilt = lean * rad
  const hip = pt(shift, -223 + drop)
  const neck = pt(shift + 132 * Math.sin(tilt), hip.y - 132 * Math.cos(tilt))
  const shoulder = (s: number) =>
    pt(neck.x + s * 48 * Math.cos(tilt), neck.y + s * 48 * Math.sin(tilt))
  const leg = (s: number): Limb => {
    const top = pt(hip.x + s * 30, hip.y)
    const h = Math.max(0, s * lift)
    const ankle = pt(s * (spread + h * 0.32 + Math.max(0, s * shape.kick)), -h)
    const length = Math.hypot(ankle.x - top.x, ankle.y - top.y)
    const bend = Math.sqrt(Math.max(0, 113 ** 2 - (length / 2) ** 2))
    const center = mid(top, ankle)
    const knee = pt(
      center.x + s * bend * lerp(0.46, 0.93, clamp((h - 35) / 48)),
      center.y - (s * bend * (ankle.x - top.x)) / length,
    )
    return [top, knee, ankle]
  }
  return {
    leftArm: arm(shoulder(-1), -arms[0], -arms[1]),
    rightArm: arm(shoulder(1), arms[2], arms[3]),
    leftLeg: leg(-1),
    rightLeg: leg(1),
    head: pt(neck.x + Math.sin(tilt) * 59, neck.y - 60),
    tilt,
  }
}

export function target(step: Step): Pose {
  return rig(move(step).shape)
}

export function drillRange(track: Track, cue: Cue) {
  const period = 60 / track.bpm
  const end = Math.min(track.duration - 0.15, cue.time + 4 * period)
  return { start: end - 8 * period, end }
}

export function chart(track: Track): Cue[] {
  const cues: Cue[] = []
  let beat = 8
  for (const phrase of track.phrases) {
    const steps = phrase.split(' ') as Step[]
    const stride = beat + 8 > track.lastBeat ? 2 : 8 / steps.length
    for (const step of steps) {
      const time = track.offset + (beat * 60) / track.bpm
      if (beat > track.lastBeat || time > track.duration - 0.65) return cues
      const { name, shape } = move(step)
      cues.push({ step, name, beat, time, pose: rig(shape) })
      beat += stride
    }
  }
  return cues
}

export function danceAt(cues: Cue[], index: number, beat: number): Pose {
  const past = cues[index - 1]
  const next = cues[index]
  const from = move(past?.step ?? 'rest').shape
  const to = next ? move(next.step).shape : from
  const length = Math.min(1.45, (next?.beat ?? 0) - (past?.beat ?? 0) - 0.22)
  const t = next ? clamp(1 + (beat - next.beat) / length) : 0
  const f = t * t * (3 - 2 * t)
  const sway = Math.sin(beat * Math.PI)
  const bounce = (1 - Math.cos(beat * Math.PI * 2)) / 2
  const arms = from.arms.map((a, i) => {
    return lerp(a, to.arms[i], f) + (i % 2 ? 6 : 3) * sway
  }) as Shape['arms']
  return rig({
    arms,
    shift: lerp(from.shift, to.shift, f) + sway * 9,
    lean: lerp(from.lean, to.lean, f) + sway * 2.8,
    spread: lerp(from.spread, to.spread, f),
    lift: lerp(from.lift, to.lift, f),
    kick: lerp(from.kick, to.kick, f),
    drop: lerp(from.drop, to.drop, f) + bounce * 10 + Math.sin(t * Math.PI) * 5,
  })
}
