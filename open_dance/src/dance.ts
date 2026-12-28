import { move } from './moves'
import type { Footwork, Groove, Step } from './moves'
import { clamp, perform } from './rig'
import type { Details } from './rig'

export { clamp, lerp } from './rig'
export type { Step } from './moves'
export type Point = { x: number; y: number; v: number; z?: number }
export type Side = 'left' | 'right'
export type Limb = [Point, Point, Point]
export type Body = {
  leftArm: Limb
  rightArm: Limb
  leftLeg: Limb
  rightLeg: Limb
  palms?: [number, number]
  toes?: [number, number]
}
export type Pose = Body & { head: Point; tilt: number; details?: Details }
export type Cue = {
  step: Step
  foot: Footwork
  name: string
  tip: string
  beat: number
  time: number
  pose: Pose
  groove: Groove
  pop: boolean
  span: number
  period: number
}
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
  grooves?: string[]
}
export const mid = (a: Point, b: Point): Point => ({
  x: (a.x + b.x) / 2,
  y: (a.y + b.y) / 2,
  v: Math.min(a.v, b.v),
})

export function target(step: Step): Pose {
  return perform(move('rest'), move(step), 1, 1, 'swing', -1)
}

export function drillRange(track: Track, cue: Cue) {
  const period = 60 / track.bpm
  const end = Math.min(track.duration - 0.15, cue.time + 4 * period)
  return { start: end - 8 * period, end }
}

export function chart(track: Track): Cue[] {
  const cues: Cue[] = []
  let beat = 6
  const period = 60 / track.bpm
  const grooves = track.grooves ?? ['swing']
  for (const [i, phrase] of track.phrases.entries()) {
    const groove = grooves[i % grooves.length] as Groove
    for (const token of phrase.split(' ')) {
      const [step, duration] = token.split(':') as [Step, string?]
      const span = Number(duration ?? 2)
      beat += span
      const time = track.offset + beat * period
      if (beat > track.lastBeat || time > track.duration - 0.65) return cues
      const { name, tip, foot } = move(step)
      cues.push({
        step,
        foot,
        name,
        tip,
        beat,
        time,
        pose: target(step),
        groove,
        span,
        period,
        pop: track.id >= 51,
      })
    }
  }
  return cues
}

export function danceAt(cues: Cue[], index: number, beat: number): Pose {
  const past = cues[index - 1]
  const next = cues[index]
  if (!next && past && beat >= past.beat + 2) return past.pose
  const reference = next ?? past
  const span = next?.span ?? 2
  const start = past?.beat ?? 6
  const idle = !past && beat < start
  const phase = idle ? (((beat % 2) + 2) % 2) / 2 : clamp((beat - start) / span)
  const from = move(past?.step ?? 'rest')
  const to = idle || !next ? from : move(next.step)
  const prior = cues[index - 2]
  const later = cues[index + 1]
  return perform(
    from,
    to,
    phase,
    span * (reference?.period ?? 0.5),
    reference?.groove ?? 'swing',
    (idle ? Math.floor(beat / 2) : index) % 2 ? 1 : -1,
    {
      prior: prior ? move(prior.step) : move('rest'),
      later: later ? move(later.step) : to,
      incoming: past && next && from.key !== 'clap' ? span / (past.span + span) : 0,
      outgoing: next && later && !idle && to.key !== 'clap' ? span / (later.span + span) : 0,
      pop: reference?.pop,
    },
  )
}
