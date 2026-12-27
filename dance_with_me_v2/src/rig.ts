import { motion } from './motion'
import type { Limb, Pose } from './dance'
import type { Groove, Hand, MoveSpec } from './moves'

export type Joint = { x: number; y: number; z: number; v: number }
export type Shoe = { contact: Joint; yaw: number; pitch: number }
export type Glove = { hand: Hand; roll: number; bend: number }
export type Details = {
  hips: number
  chest: number
  face: number
  left: { shoe: Shoe; glove: Glove }
  right: { shoe: Shoe; glove: Glove }
}
const rad = Math.PI / 180
const legBone = 113
export const clamp = (n: number, low = 0, high = 1) => Math.max(low, Math.min(n, high))
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t
const smooth = (t: number) => t * t * (3 - 2 * t)
const ramp = (u: number, a: number, b: number) => smooth(clamp((u - a) / (b - a)))
const joint = (x: number, y: number, z: number): Joint => ({ x, y, z, v: 1 })
const axis = (a: Joint, b: Joint) => joint(b.x - a.x, b.y - a.y, b.z - a.z)
const norm = (v: Joint) => Math.hypot(v.x, v.y, v.z)
const add = (p: Joint, v: Joint, k = 1) => joint(p.x + v.x * k, p.y + v.y * k, p.z + v.z * k)
const mix = (a: Joint, b: Joint, t: number) => add(a, axis(a, b), t)
const direction = (yaw: number) => joint(Math.sin(yaw), 0, Math.cos(yaw))
const across = (angle: number, yaw: number) =>
  joint(Math.cos(angle) * Math.cos(yaw), Math.sin(angle), -Math.cos(angle) * Math.sin(yaw))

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

function walk(a: Shoe, b: Shoe, u: number) {
  const gap = norm(axis(a.contact, b.contact))
  const foot = blendFoot(a, b, ramp(u, 0.095, 0.92))
  if (gap < 1) return foot
  const travel = Math.sin(Math.PI * u)
  foot.contact.y -= travel * Math.min(40, gap * 0.36)
  foot.pitch += travel * 0.36
  return foot
}

function stride(from: MoveSpec, to: MoveSpec, s: number, u: number) {
  const origin = stepFoot(from, s)
  const goal = stepFoot(to, s)
  const neutral = shoe(s)
  const changeSide = from.side !== to.side && from.foot !== 'plant' && to.foot !== 'plant'
  if (changeSide)
    return s === from.side
      ? walk(origin, goal, clamp(u / 0.43))
      : walk(origin, goal, clamp((u - 0.52) / 0.48))
  if (from.foot === 'turn' || to.foot === 'turn') return walk(origin, goal, u)
  if (to.foot === 'jump' || to.foot === 'skip') return walk(origin, neutral, clamp(u / 0.6))
  if (from.foot === 'skip' || from.foot === 'jump')
    return walk(neutral, goal, clamp((u - 0.4) / 0.6))
  return walk(origin, goal, u)
}

// Keep the ball of the supporting foot in world space, including through a pivot.
function ankle(foot: Shoe) {
  const { yaw, pitch, contact } = foot
  const toe = pitch >= 0 ? 32 : -18
  const p = add(contact, direction(yaw), -32 + toe * (1 - Math.cos(pitch)) + 26 * Math.sin(pitch))
  p.y -= toe * Math.sin(pitch) - 26 * (1 - Math.cos(pitch))
  return p
}

function knee(hip: Joint, ankle: Joint, yaw: number) {
  const line = axis(hip, ankle)
  const d = norm(line)
  const pole = direction(yaw)
  pole.y = lerp(-0.32, 0.45, ramp(-line.z, 32, 80))
  const along = (pole.x * line.x + pole.y * line.y + pole.z * line.z) / (d * d)
  const normal = add(pole, line, -along)
  const bend = Math.sqrt(Math.max(0, legBone ** 2 - (d * d) / 4))
  return add(mix(hip, ankle, 0.5), normal, bend / norm(normal))
}

function extend(
  start: Joint,
  yaw: number,
  s: number,
  angle: number,
  depth: number,
  length: number,
) {
  const a = angle * rad
  const horizontal = s * Math.sin(a) * Math.cos(depth)
  const p = add(start, across(0, yaw), horizontal * length)
  p.y += length * Math.cos(a) * Math.cos(depth)
  return add(p, direction(yaw), length * Math.sin(depth))
}

function arms(step: MoveSpec, s: number) {
  const { arms, foot, side, hand, key } = step
  const i = s === side ? 0 : 2
  const angle = arms[i]
  const forearm = arms[i + 1]
  const wrist =
    key === 'vogue' ? -55 : key === 'fan' ? 45 : hand === 'back' ? -17 : hand === 'heart' ? 21 : 0
  const depth = foot === 'turn' ? 0.94 : forearm < 0 || forearm > 180 ? 0.35 : 0.08
  return { angle, bend: forearm - angle, depth, wrist, roll: hand === 'back' ? -1 : 1 }
}

function arm(
  shoulder: Joint,
  s: number,
  chest: number,
  from: MoveSpec,
  to: MoveSpec,
  u: number,
  fold: number,
  flourish: number,
  profile: number[][],
  lead: number,
) {
  const a = arms(from, s)
  const b = arms(to, s)
  const early = ramp(u, 0.13, 0.965)
  const late = ramp(u, 0.24, 0.995)
  const channel = s === lead ? 6 : 8
  const lift = sample(profile[channel], u)
  const curl = sample(profile[channel + 1], u)
  const upper = lerp(lerp(a.angle, b.angle, early) + lift, 28, fold)
  const flex = lerp(a.bend, b.bend, late)
  const bend = lerp(clamp(flex + curl * clamp(flex / 25, -1, 1), -150, 150), -135, fold)
  const reach = lerp(lerp(a.depth, b.depth, late), 0.81, fold)
  const hand = u < 0.5 ? from.hand : to.hand
  const elbow = extend(shoulder, chest, s, upper, reach * 0.54, 77)
  const wrist = extend(elbow, chest, s, upper + bend + flourish, reach, 72)
  const glove = {
    hand,
    roll: lerp(a.roll, b.roll, late),
    bend: rad * (lerp(a.wrist, b.wrist, late) + flourish),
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
  const raised = sample(motion.pivot[0], progress)
  const pivot = joint(-dir * 62, 0, 30)
  const contact = add(add(pivot, across(0, hipYaw), s * 51), direction(hipYaw), 19)
  contact.y = -30 - Math.max(0, raised) * 0.71
  foot.contact = mix(base.contact, contact, fold)
  foot.yaw += s * fold * 0.34
  return foot
}

function airborne(step: MoveSpec, seconds: number, s: number, base: Shoe) {
  if (step.foot !== 'jump' && step.foot !== 'skip') return base
  const top = step.foot === 'skip' ? 25 : 47
  const height = Math.max(0, top - 1350 * seconds ** 2)
  const lift = height / top
  const skip = step.foot === 'skip'
  const foot = shoe(s, skip ? 64 : 120, skip ? 14 : 32, skip ? 35 : 45, 0, skip ? 23 : 13)
  const pose = blendFoot(base, foot, lift)
  pose.contact.y -= height + (skip && step.side === s ? lift * 46 : 0)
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
): Pose {
  const u = clamp(t)
  const blend = ramp(u, 0.06, 0.93)
  const a = position(from)
  const b = position(to)
  const profile = motion[style]
  const spin = to.foot === 'spin'
  const turning = spin ? ramp(u, 0.18, 0.82) : 0
  const gather = spin ? ramp(u, 0.01, 0.26) * (1 - ramp(u, 0.77, 0.99)) : 0
  const wave = Math.sin(u * 2 * Math.PI)
  const transfer = from.side !== to.side && from.foot !== 'plant' && to.foot !== 'plant'
  const jump = to.foot === 'jump' || to.foot === 'skip'
  const land = from.foot === 'jump' || from.foot === 'skip'
  const takingOff = jump && (!land || u >= 0.5)
  const jumpStep = takingOff ? to : from
  const flight = takingOff ? (1 - u) * seconds : land ? u * seconds : Infinity
  const accent = (i: number) => sample(profile[i], u) * (i === 1 ? 1 : lead) * (1 - gather) * 0.65
  const turn = (i: number) => sample(motion.pivot[i], turning) * to.side
  const hips = rad * (lerp(a.hips, b.hips, blend) * (1 - gather) + turn(2) + accent(2))
  const chest = rad * (lerp(a.chest, b.chest, blend) * (1 - gather) + turn(3) + accent(3))
  const face =
    rad *
    (lerp(a.head, b.head, ramp(u, 0.03, 0.83)) +
      to.side * 360 * ramp(turning, 0.24, 0.73) +
      accent(3) * 0.4)
  const feet = (s: number) => {
    let foot = stride(from, to, s, u)
    if (spin) foot = spinFoot(s, to.side, foot, turning, hips, gather)
    if (jump || land) foot = airborne(jumpStep, flight, s, foot)
    if (!spin && !jump && !land && from.foot === 'plant' && to.foot === 'plant' && s === lead) {
      const spring = clamp(sample(profile[5], u) / 100)
      foot.contact.y -= spring * 23
      foot.pitch += spring * 0.32
    }
    return foot
  }
  const left = feet(-1),
    right = feet(1)
  const ankles = [ankle(left), ankle(right)]
  const weight = transfer ? ramp(u, 0.21, 0.77) : blend
  const center = lerp(from.weight, to.weight, weight)
  const height =
    jump || land ? Math.max(0, (jumpStep.foot === 'jump' ? 47 : 25) - 1350 * flight ** 2) : 0
  const soften = (s: number) => Math.max(0, 1 - Math.abs(flight - s) / 0.16)
  const landing = 32 * soften(0.235)
  const drop = lerp(from.sink, to.sink, blend) + accent(1) + 8 * wave ** 2 + landing - height
  const base = joint(lerp(center, -to.side * 56, gather) + accent(0), -217 + drop, 0)
  base.y = lerp(base.y, -188 + sample(motion.pivot[1], turning), gather)
  base.z = lerp(0, 19, gather)
  const roll = rad * accent(4)
  const delta = across(-roll * 0.5, hips)
  for (const [i, p] of ankles.entries()) {
    const s = i ? 1 : -1
    const h = add(base, delta, s * 30)
    const flat = (p.x - h.x) ** 2 + (p.z - h.z) ** 2
    base.y = Math.max(base.y, p.y - s * 30 * delta.y - Math.sqrt(Math.max(0, 225 ** 2 - flat)))
  }
  const tilt = rad * lerp(from.lean, to.lean, blend) * (1 - gather) + roll * 0.46
  const neck = add(base, joint(Math.sin(tilt), -Math.cos(tilt), 0), 132)
  const rope = to.foot === 'skip' || from.foot === 'skip'
  const flourish = rope ? wave * 31 : wave * 6
  const half = (s: number) => {
    const shoe = s < 0 ? left : right
    const foot = ankles[s < 0 ? 0 : 1]
    const hip = add(base, delta, 30 * s)
    const relative = Math.atan2(Math.sin(shoe.yaw - hips), Math.cos(shoe.yaw - hips))
    const kneeYaw = hips + relative * lerp(0.44, 1, ramp(drop, 20, 44))
    const leg: Limb = [hip, knee(hip, foot, kneeYaw), foot]
    const shoulder = add(neck, across(tilt + roll, chest), s * 48)
    const { limb, glove } = arm(shoulder, s, chest, from, to, u, gather, flourish, profile, lead)
    return { arm: limb, leg, details: { shoe, glove } }
  }
  const l = half(-1),
    r = half(1)
  const head = add(add(neck, joint(Math.sin(tilt), -Math.cos(tilt), 0), 60), direction(face), 8)
  return {
    leftArm: l.arm,
    rightArm: r.arm,
    leftLeg: l.leg,
    rightLeg: r.leg,
    head,
    tilt,
    details: { hips, chest, face, left: l.details, right: r.details },
  }
}
