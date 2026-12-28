import { motion } from './motion'
import type { Limb, Pose } from './dance'
import type { Groove, Hand, MoveSpec } from './moves'

export type Joint = { x: number; y: number; z: number; v: number }
export type Shoe = { contact: Joint; yaw: number; pitch: number }
export type Glove = {
  axis: Joint
  hand: Hand
  roll: number
  twist: number
  bend: number
  flex: number
  relax: number
  splay: number
  grip: number
  point: number
  heart: number
  join: number
}
type Passage = {
  prior: MoveSpec
  later: MoveSpec
  incoming: number
  outgoing: number
  pop?: boolean
}
export type Details = {
  hips: number
  chest: number
  face: number
  nod: number
  pitch: number
  left: { shoe: Shoe; glove: Glove }
  right: { shoe: Shoe; glove: Glove }
}
const rad = Math.PI / 180
const legBone = 113
export const clamp = (n: number, low = 0, high = 1) => Math.max(low, Math.min(n, high))
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t
const smooth = (t: number) => t * t * (3 - 2 * t)
const ramp = (u: number, a: number, b: number) => smooth(clamp((u - a) / (b - a)))
const arc = (u: number) => Math.sin(Math.PI * clamp(u)) ** 2
const phase = (u: number, shift: number) => u + shift * arc(u)

function softLimit(value: number, start: number, range: number) {
  if (value <= start) return value
  return start + range * Math.tanh((value - start) / range)
}

function softMax(a: number, b: number, radius: number) {
  const gap = Math.max(0, radius - Math.abs(a - b))
  return Math.max(a, b) + gap ** 2 / (4 * radius)
}

// Hermite tangents are in real beat time, including across unequal cue lengths.
function flow(p: Passage, t: number, before: number, a: number, b: number, after: number) {
  const left = (b - before) * p.incoming
  const right = (after - a) * p.outgoing
  return lerp(a, b, smooth(t)) + t * (1 - t) * (left * (1 - t) - right * t) * 0.85
}

const joint = (x: number, y: number, z: number): Joint => ({ x, y, z, v: 1 })
const axis = (a: Joint, b: Joint) => joint(b.x - a.x, b.y - a.y, b.z - a.z)
const norm = (v: Joint) => Math.hypot(v.x, v.y, v.z)
const dot = (a: Joint, b: Joint) => a.x * b.x + a.y * b.y + a.z * b.z
const unit = (v: Joint) => {
  const d = norm(v)
  return joint(v.x / d, v.y / d, v.z / d)
}
const add = (p: Joint, v: Joint, k = 1) => joint(p.x + v.x * k, p.y + v.y * k, p.z + v.z * k)
const mix = (a: Joint, b: Joint, t: number) => add(a, axis(a, b), t)
const direction = (yaw: number) => joint(Math.sin(yaw), 0, Math.cos(yaw))
const across = (angle: number, yaw: number) =>
  joint(Math.cos(angle) * Math.cos(yaw), Math.sin(angle), -Math.cos(angle) * Math.sin(yaw))

// Smooth high-frequency capture noise once, before resampling at the display rate.
function filter(row: number[]) {
  return row.map((v, i) => {
    if (i === 0 || i === row.length - 1) return v
    const pair = (n: number) => row[Math.max(0, i - n)] + row[Math.min(i + n, row.length - 1)]
    return (v * 20 + pair(1) * 15 + pair(2) * 6 + pair(3)) / 64
  })
}

const profiles = Object.fromEntries(
  Object.entries(motion).map(([key, rows]) => [key, rows.map((row) => filter(filter(row)))]),
)

function sample(row: number[], u: number) {
  const x = clamp(u) * (row.length - 1)
  const i = Math.floor(x)
  const t = x - i
  const a = row[i - 1] ?? row[i],
    b = row[i],
    c = row[i + 1] ?? b,
    d = row[i + 2] ?? c
  return b + (t / 2) * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
}

function shoe(side: number, x = 62, z = 30, heading = 23, rise = 0, pitch = 0): Shoe {
  return { contact: joint(side * x, -rise, z), yaw: side * heading * rad, pitch: pitch * rad }
}

function stepFoot(step: MoveSpec, s: number) {
  if (step.side !== s) return step.foot === 'turn' ? shoe(s, 62, 30, -49) : shoe(s)
  switch (step.foot) {
    case 'tap':
      return shoe(s, 144, 44, 65, 0, 33)
    case 'lunge':
      return shoe(s, 118, 40, 37)
    case 'heel':
      return shoe(s, 101, 110, 47, 0, -24)
    case 'knee':
      return shoe(s, 51, 85, 26, 77, 34)
    case 'kick':
      return shoe(s, 186, 60, 74, 105, 12)
    case 'hook':
      return shoe(s, 98, -68, -45, 124, 59)
    case 'mambo':
      return shoe(s, 71, 133, 16)
    case 'turn':
      return shoe(s, 109, 82, 85)
    case 'back':
      return shoe(s, 78, -83, 21, 0, 25)
    case 'arabesque':
      return shoe(s, 142, -81, 68, 76, 29)
    case 'cross':
      return shoe(s, step.key === 'frame' ? -8 : step.key === 'vogue' ? -23 : -35, 111, 12, 0, 30)
    case 'flick':
      return shoe(s, 89, 154, 42, 59, -13)
    default:
      return shoe(s)
  }
}

function blendFoot(a: Shoe, b: Shoe, t: number) {
  return {
    contact: mix(a.contact, b.contact, t),
    yaw: lerp(a.yaw, b.yaw, t),
    pitch: lerp(a.pitch, b.pitch, t),
  }
}

function walk(a: Shoe, b: Shoe, u: number, kick: number) {
  const gap = norm(axis(a.contact, b.contact))
  const foot = blendFoot(a, b, ramp(u, 0.045, 0.955))
  if (gap < 1) return foot
  const swinging = Math.min(a.contact.y, b.contact.y) < -1
  const travel = arc(u)
  foot.contact.y -= travel * Math.min(swinging ? 13 : 32, gap * 0.28)
  foot.pitch += arc(phase(u, 0.1)) * (swinging ? 0.14 : 0.32)
  if (kick) {
    const side = Math.sign(kick > 0 ? b.contact.x : a.contact.x)
    const chamber = arc(phase(u, 0.07 * kick))
    foot.contact = mix(foot.contact, joint(side * 74, -81, 94), 0.72 * chamber)
    foot.pitch += 0.31 * chamber
  }
  return foot
}

function stride(from: MoveSpec, to: MoveSpec, s: number, u: number) {
  const origin = stepFoot(from, s)
  const goal = stepFoot(to, s)
  const changeSide = from.side !== to.side && from.foot !== 'plant' && to.foot !== 'plant'
  const kick =
    to.foot === 'kick' && to.side === s ? 1 : from.foot === 'kick' && from.side === s ? -1 : 0
  let progress = u
  if (to.foot === 'jump' || to.foot === 'skip') progress = u / 0.62
  else if (from.foot === 'skip' || from.foot === 'jump') progress = (u - 0.38) / 0.62
  else if (changeSide) progress = 2 * u - (s === from.side ? 0 : 1)
  return walk(origin, goal, clamp(progress), kick)
}

// Keep the ball of the supporting foot in world space, including through a pivot.
function ankle(foot: Shoe) {
  const { yaw, pitch, contact } = foot
  const toe = lerp(-18, 32, ramp(pitch, -0.08, 0.08))
  const p = add(contact, direction(yaw), -32 + toe * (1 - Math.cos(pitch)) + 26 * Math.sin(pitch))
  p.y -= toe * Math.sin(pitch) - 26 * (1 - Math.cos(pitch))
  return p
}

function knee(hip: Joint, ankle: Joint, yaw: number) {
  const line = axis(hip, ankle)
  const d = norm(line)
  const pole = direction(yaw)
  pole.y = lerp(-0.32, 0.45, ramp(-line.z, -65, 105))
  const along = (pole.x * line.x + pole.y * line.y + pole.z * line.z) / (d * d)
  const normal = add(pole, line, -along)
  const bend = Math.sqrt(Math.max(0, legBone ** 2 - (d * d) / 4))
  return add(mix(hip, ankle, 0.5), normal, bend / norm(normal))
}

function mixAxes(x: Joint, y: Joint, angle: number) {
  return add(add(joint(0, 0, 0), x, Math.cos(angle)), y, Math.sin(angle))
}

const crossDepth = (s: number) => (s < 0 ? 0.64 : 1.1)
const spreadHands = new Set(['fan', 'raise', 'jump', 'star', 'up'])
const wristAngles: Partial<Record<MoveSpec['key'], [bend: number, flex: number]>> = {
  clap: [-13, -34],
  fan: [12, -27],
  vogue: [-14, 39],
}

function arms(step: MoveSpec, s: number) {
  const { arms, foot, side, key } = step
  const lead = key === 'cross' ? -1 : side
  const i = s === lead ? 0 : 2
  const angle = arms[i]
  const forearm = arms[i + 1]
  const hand = step.hand === 'point' && forearm < 0 ? 'fist' : step.hand
  const clap = key === 'clap'
  const angles = wristAngles[key]
  const wrist = angles?.[0] ?? (hand === 'heart' ? 8 : 0)
  const wristFlex = angles?.[1] ?? (key === 'cross' && s < 0 ? -27 : 0)
  let reach = foot === 'turn' ? 0.94 : forearm < 0 || forearm > 180 ? 0.35 : 0.08
  if (key === 'cross') reach = s < 0 ? 0.26 : 0.68
  if (key === 'fan') reach = 0.58
  if (clap) reach = 0.42
  let depth = angle < 0 ? 0.91 : reach * 0.54
  if (key === 'cross') depth = crossDepth(s)
  if (clap) depth = 0.46
  const delta = (forearm - angle) * rad
  const along = Math.cos(reach) * Math.cos(delta)
  const forward = Math.sin(reach)
  // Decompose the forearm into elbow flexion and a swivel around the upper arm.
  const flex = Math.acos(clamp(along * Math.cos(depth) + forward * Math.sin(depth), -1, 1))
  const hinge = Math.atan2(
    forward * Math.cos(depth) - along * Math.sin(depth),
    Math.cos(reach) * Math.sin(delta),
  )
  // Counter the twist introduced by carrying the sleeve frame around a bent elbow.
  const front = Math.atan2(
    -Math.sin(delta) * (Math.sin(depth) + forward),
    Math.cos(depth) * Math.cos(reach) + Math.cos(delta) * (1 + Math.sin(depth) * forward),
  )
  // With a nearly straight arm we can turn the elbow to present either side of the hand.
  const extended = flex < 18 * rad && (hand === 'palm' || hand === 'back')
  const back = extended ? hand === 'back' : hinge + front > Math.PI / 2
  const roll = key === 'rest' ? -0.4 : clap ? 0 : back ? -1 : 1
  // Turn both palms inward until the padded fingertips meet.
  const twist = clap ? -2.414 : front - (1 - roll) * Math.PI * 0.5
  const swivel = extended ? clamp(hinge, -twist - 1.45, -twist + 1.45) : hinge
  const splay = spreadHands.has(key) ? 1 : key === 'wave' && s === lead ? 0.68 : 0
  return { angle, flex, swivel, depth, wrist, wristFlex, roll, twist, hand, splay }
}

function arm(
  shoulder: Joint,
  head: Joint,
  [hip, knee]: [Joint, Joint, Joint],
  s: number,
  chest: number,
  from: MoveSpec,
  to: MoveSpec,
  u: number,
  fold: number,
  flourish: number,
  profile: number[][],
  lead: number,
  passage: Passage,
) {
  const prior = arms(passage.prior, s)
  const a = arms(from, s)
  const b = arms(to, s)
  const later = arms(passage.later, s)
  const swing = arc(u)
  const flick = passage.pop ? swing * Math.sin(2 * Math.PI * u) : 0
  const joining = from.key === 'clap' || to.key === 'clap'
  const early = joining ? u : phase(u - flick * 0.031, s === lead ? 0.086 : 0.04)
  const late = joining ? u : phase(u - flick * 0.026, s === lead ? -0.045 : -0.09)
  const curve = (name: Exclude<keyof typeof a, 'hand'>, time: number) =>
    flow(passage, time, prior[name], a[name], b[name], later[name])
  const channel = s === lead ? 6 : 8
  const lift = sample(profile[channel], u)
  const curl = sample(profile[channel + 1], u)
  const point = from.key === 'disco' || to.key === 'disco'
  const frame = from.key === 'frame' && to.key === 'frame'
  const ready = from.key === 'rest' && to.key === 'rest' && s === lead
  const rope = from.foot === 'skip' || to.foot === 'skip'
  const winding = rope ? arc(phase(u, 0.16)) : 0
  const flourishUp = joining ? 23 : ready ? 29 : point ? -13 : frame ? 18 : 0
  const fan = from.key === 'fan' || to.key === 'fan'
  const crossing = from.key === 'cross' || to.key === 'cross'
  const spread = crossing ? swing / (0.32 + 0.68 * swing) : 0
  const angle =
    curve('angle', early) + 42 * spread + (lift * 1.65 + flourishUp) * swing - winding * 7
  const upper = rad * lerp(softLimit(angle, 140, 11), 35 + s * to.side * 8, fold)
  const depth = lerp(curve('depth', early) + swing * 0.12 + winding * 0.25, 0.44, fold)
  const cross = lerp(Number(from.key === 'cross'), Number(to.key === 'cross'), smooth(u))
  const forwardReach = lerp(1.02, crossDepth(s), cross) * (1 - ramp(upper, -0.19, 0.56))
  const reach = softMax(depth, forwardReach, 0.18)
  const curlUp = ready ? 43 : point ? 24 : 11
  const flexion = curve('flex', late) + (curl + curlUp) * swing * rad + flourish * 0.38
  const flex = lerp(clamp(flexion, 0, 2.54), 2.14 - s * to.side * 0.12, fold)
  const hinge = clamp(curve('swivel', late), 0, Math.PI)
  const swivel = lerp(lerp(hinge, 1.38, fan ? swing * 0.7 : 0), 2.14, fold)
  const out = across(0, chest)
  const forward = direction(chest)
  const radial = add(joint(0, Math.cos(upper), 0), out, s * Math.sin(upper))
  const tangent = add(joint(0, -Math.sin(upper), 0), out, s * Math.cos(upper))
  const upperArm = mixAxes(radial, forward, reach)
  const normal = mixAxes(forward, radial, -reach)
  const lowerArm = mixAxes(upperArm, mixAxes(tangent, normal, swivel), flex)
  // Let the shoulder follow the front wrist while the other hand passes behind it.
  if (s > 0 && cross) shoulder = add(shoulder, forward, 24 * cross)
  const elbow = add(shoulder, upperArm, 77)
  const palm = add(elbow, lowerArm, 95)
  const nearHead = 1 - ramp(norm(axis(head, palm)), 42, 116)
  const reachIn = axis(shoulder, palm)
  const acrossBody = 1 - ramp(Math.abs(dot(reachIn, out) + s * 48), 16, 75)
  const inFront = acrossBody * (1 - ramp(dot(reachIn, forward), 20, 78)) * ramp(reachIn.y, -25, 25)
  const besideEar = 1 - ramp(norm(axis(head, add(elbow, lowerArm, 36))), 55, 86)
  // Guide the hand around the thigh as a knee rises or the arm comes down.
  const thigh = axis(hip, knee)
  const along = clamp(dot(axis(hip, palm), thigh) / legBone ** 2)
  const nearLeg = 1 - ramp(norm(axis(add(hip, thigh, along), palm)), 8, 132)
  const avoid = 1 - cross ** 3
  // Separate the gloves before the forearms turn out of a clap.
  const separate = joining ? (0.55 * swing) / (0.16 + 0.84 * swing) : 0
  const lateral = (nearHead * 0.6 + besideEar * 0.55) * avoid + nearLeg * 0.3 + separate
  const outward = add(lowerArm, out, s * lateral)
  if (s < 0) outward.y -= 2.52 * spread * (1 - spread) * Math.max(0, radial.y) ** 2
  const over = spread * (s > 0 ? 1.4 : 0.9) + nearLeg * 0.66
  const forearm = unit(add(outward, forward, (inFront * 0.52 + nearHead * 0.75) * avoid + over))
  const wrist = add(elbow, forearm, 72)
  const release = ramp(late, 0.18, 0.87)
  const finger = (...types: Hand[]) =>
    lerp(Number(types.includes(a.hand)), Number(types.includes(b.hand)), release)
  const rotation = (curve('twist', late) + swivel) * (1 - fold)
  const roll = lerp(a.roll, b.roll, late)
  const hand = release < 0.5 ? a.hand : b.hand
  const glove: Glove = {
    axis: joint(s * tangent.x, s * tangent.y, s * tangent.z),
    hand: hand === 'palm' || hand === 'back' ? (roll < 0 ? 'back' : 'palm') : hand,
    roll,
    twist: Math.sign(rotation) * softLimit(Math.abs(rotation), 1.22, 0.26) - swivel,
    bend: rad * clamp(curve('wrist', late) + 10 * flick, -16, 16),
    flex: rad * curve('wristFlex', late) + flourish,
    relax: lerp(Number(from.key === 'rest'), Number(to.key === 'rest'), release) * (1 - fold),
    splay: lerp(a.splay, b.splay, release) * (1 - fold),
    grip: lerp(finger('point', 'heart', 'fist'), 0.84, fold),
    point: finger('point') * (1 - fold),
    heart: finger('heart') * (1 - fold),
    join: finger('clap') * (1 - fold),
  }
  return { limb: [shoulder, elbow, wrist] as Limb, glove }
}

function spinFoot(
  s: number,
  dir: number,
  base: Shoe,
  progress: number,
  hipYaw: number,
  fold: number,
) {
  const support = shoe(s)
  support.pitch = 0.55
  const foot = blendFoot(base, support, fold)
  foot.yaw += hipYaw
  if (s === -dir) return foot
  const raised = sample(profiles.pivot[0], progress)
  const pivot = joint(-dir * 62, 0, 30)
  const contact = add(add(pivot, across(0, hipYaw), s * 51), direction(hipYaw), 19)
  contact.y = -30 - Math.max(0, raised) * 0.71
  foot.contact = mix(base.contact, contact, fold)
  foot.yaw += s * fold * 0.34
  return foot
}

function leap(step: MoveSpec, seconds: number) {
  const skip = step.foot === 'skip'
  const jumping = skip || step.foot === 'jump'
  const duration = skip ? 0.17 : 0.225
  const lift = jumping ? Math.max(0, 1 - (seconds / duration) ** 2) ** 2 : 0
  const height = lift * (skip ? 25 : 47)
  const compression = jumping ? arc((seconds - duration * 0.44) / (skip ? 0.27 : 0.37)) : 0
  return { height, lift, compression, skip, side: step.side }
}

function airborne(flight: ReturnType<typeof leap>, s: number, base: Shoe) {
  const { skip, side, lift, height } = flight
  if (!lift) return base
  const foot = shoe(s, skip ? 64 : 120, skip ? 14 : 32, skip ? 35 : 45, 0, skip ? 23 : 13)
  const pose = blendFoot(base, foot, lift)
  pose.contact.y -= height + (skip && side === s ? lift * 46 : 0)
  return pose
}

function position(step: MoveSpec) {
  const { side, foot, key } = step
  if (foot === 'turn') return { hips: side * 68, chest: side * 84, head: side * 78 }
  if (foot === 'hook') return { hips: -side * 41, chest: -side * 33, head: -side * 17 }
  const facing =
    key === 'twist'
      ? 41
      : foot === 'mambo'
        ? 23
        : foot === 'cross'
          ? -18
          : foot === 'lunge'
            ? 17
            : 0
  return {
    hips: side * facing,
    chest: side * (key === 'twist' ? -21 : facing * 0.5),
    head: side * facing * 0.24,
  }
}

export function perform(
  from: MoveSpec,
  to: MoveSpec,
  t: number,
  seconds: number,
  style: Groove,
  lead: number,
  passage: Passage = { prior: from, later: to, incoming: 0, outgoing: 0 },
): Pose {
  const u = clamp(t)
  const envelope = arc(u)
  const swing = Math.sin(2 * Math.PI * u) * envelope
  const profile = profiles[style]
  const prior = position(passage.prior)
  const a = position(from)
  const b = position(to)
  const later = position(passage.later)
  const spin = to.foot === 'spin'
  const turning = spin ? ramp(u, 0.095, 0.905) : 0
  const gather = spin ? ramp(u, 0, 0.31) * (1 - ramp(u, 0.69, 1)) : 0
  const land = leap(from, u * seconds)
  const jump = leap(to, (1 - u) * seconds)
  const flight = jump.lift ? jump : land
  const transfer = from.side !== to.side && from.foot !== 'plant' && to.foot !== 'plant'
  const accent = (i: number) =>
    sample(profile[i], u) * (i === 1 ? 1 : lead) * (1 - gather) * envelope
  const turn = (i: number) => (sample(profiles.pivot[i], turning) * 0.4 + turning * 216) * to.side
  const yaw = (key: keyof typeof a, advance: number) =>
    flow(passage, phase(u, advance), prior[key], a[key], b[key], later[key]) * (1 - gather)
  const hipTurn = rad * turn(2)
  const hips =
    hipTurn + rad * (yaw('hips', 0.06) + accent(2) + swing * lead * (passage.pop ? 5 : 9))
  const chest =
    rad * (yaw('chest', 0.014) + turn(3) + accent(3) - swing * lead * (passage.pop ? 11 : 7))
  const spot = spin ? to.side * 360 * ramp(phase(u, 0.016), 0.14, 0.84) : 0
  const face = rad * (yaw('head', 0.1) + spot + accent(3) * 0.4 + swing * lead * 3)
  const feet = (s: number) => {
    let foot = stride(from, to, s, u)
    if (spin) foot = spinFoot(s, to.side, foot, turning, hipTurn, gather)
    if (s === lead && from.foot === 'plant' && to.foot === 'plant') {
      const roll = clamp(sample(profile[5], u) / 100) * envelope
      foot.pitch += roll * 0.42
    }
    return airborne(flight, s, foot)
  }
  const left = feet(-1)
  const right = feet(1)
  const ankles = [ankle(left), ankle(right)]
  const body = (key: 'weight' | 'sink' | 'lean', time: number) =>
    flow(passage, time, passage.prior[key], from[key], to[key], passage.later[key])
  const travel = transfer ? u - swing * 0.075 : u
  const center = body('weight', travel)
  const cushion =
    land.compression * (land.skip ? 14 : 26) + jump.compression * (jump.skip ? 13 : 24)
  const dip = envelope * (transfer ? 10 : 5) + 4 * Math.sin(2 * Math.PI * u) ** 2
  const sink = body('sink', u)
  const drop = sink + accent(1) * 0.85 + dip + cushion - flight.height
  const warmup = from.key === 'rest' && to.key === 'rest'
  const sway = center + accent(0) + lead * (warmup ? 26 * envelope : swing * (passage.pop ? 7 : 12))
  const balance = Math.sign(sway) * softLimit(Math.abs(sway), 62, 16)
  const base = joint(lerp(balance, -to.side * 56, gather), -217 + drop, 0)
  base.y = lerp(base.y, -193 + sample(profiles.pivot[1], turning) * 0.62, gather)
  base.z = lerp(0, 19, gather)
  const roll =
    rad * (accent(4) + swing * lead * (passage.pop ? 7 : 5) + center * 0.07) * (1 - gather)
  const delta = across(-roll * 0.6, hips)
  for (const [i, p] of ankles.entries()) {
    const s = i ? 1 : -1
    const h = add(base, delta, s * 30)
    const flat = (p.x - h.x) ** 2 + (p.z - h.z) ** 2
    const limit = p.y - s * 30 * delta.y - Math.sqrt(Math.max(0, 224 ** 2 - flat))
    // Give the hip a soft stop before the knee would lock straight.
    base.y = softMax(base.y, limit, 18)
  }
  const tilt = rad * body('lean', phase(u, -0.045)) * (1 - gather) + roll * 0.39
  const pitch = rad * (sink * 0.24 + cushion * 0.42 + 4 * swing)
  const spine = mixAxes(joint(Math.sin(tilt), -Math.cos(tilt), 0), direction(chest), pitch)
  const neck = add(base, unit(spine), 132)
  const head = add(add(neck, joint(Math.sin(tilt), -Math.cos(tilt), 0), 60), direction(face), 8)
  const nod = pitch * 0.4 + rad * (4 * swing + accent(1) * 0.24)
  const rope = to.foot === 'skip' || from.foot === 'skip'
  const flourish = rad * swing * (rope ? 33 : 11)
  const half = (s: number) => {
    const shoe = s < 0 ? left : right
    const foot = ankles[s < 0 ? 0 : 1]
    const hip = add(base, delta, 30 * s)
    const kneeYaw = lerp(hips, shoe.yaw, lerp(0.44, 1, ramp(sink, 20, 44)))
    const leg: [Joint, Joint, Joint] = [hip, knee(hip, foot, kneeYaw), foot]
    const shoulder = add(neck, across(tilt + roll, chest), s * 48)
    const { limb, glove } = arm(
      shoulder,
      head,
      leg,
      s,
      chest,
      from,
      to,
      u,
      gather,
      flourish,
      profile,
      lead,
      passage,
    )
    return { arm: limb, leg, details: { shoe, glove } }
  }
  const l = half(-1)
  const r = half(1)
  return {
    leftArm: l.arm,
    rightArm: r.arm,
    leftLeg: l.leg,
    rightLeg: r.leg,
    head,
    tilt,
    details: { hips, chest, face, nod, pitch, left: l.details, right: r.details },
  }
}
