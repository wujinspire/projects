import { Partners } from './duo'
import type { Candidate } from './duo'
import { solo } from './score'
import type { Frame, Players } from './score'

export function validPortrait(src: unknown): src is string {
  return (
    typeof src === 'string' &&
    src.length <= 20_024 &&
    /^data:image\/jpeg;base64,[a-zA-Z0-9+/]+=*$/.test(src)
  )
}

export function headCrop(person: Candidate, width: number, height: number) {
  const {
    nose,
    eyes: [a, b],
    mouth: [l, r],
  } = person
  if ([nose, a, b].some((p) => (p.visibility ?? 0) < 0.75)) return
  const span = Math.hypot((a.x - b.x) * width, (a.y - b.y) * height)
  const heightOfFace = Math.abs((l.y + r.y - a.y - b.y) * 0.5 * height)
  const extent = Math.min(Math.max(span * 4.5, heightOfFace * 4.2), person.size * width * 1.05)
  const x = ((a.x + b.x + nose.x) * width) / 3
  const y = (a.y + b.y + 2 * nose.y) * height * 0.25
  if (extent < 22 || Math.abs(nose.x * width - x) > span * 0.55) return
  return { x, y, extent, quality: 0.3 + Math.min(100, extent) * 0.001 }
}

export class RoundPortraits {
  private seats = new Partners()
  private best: Frame['portrait'][] = []
  private duo = false

  observe(players: Players, duo: boolean, now: number) {
    if (this.duo !== duo) {
      this.duo = duo
      this.best = []
      this.seats = new Partners()
    }
    const facesOnly = players.every((p) => !p.body && p.face)
    const frames = duo ? (facesOnly ? players : this.seats.place(players, now)) : [solo(players)]
    frames.forEach(({ body, face, facing, portrait }, i) => {
      if ((!body && !face) || !portrait || !validPortrait(portrait.jpeg)) return
      if (!body && (this.best[i] || (!duo && facesOnly))) return
      if (portrait.jpeg === this.best[1 - i]?.jpeg) return
      const quality = body ? portrait.quality + (facing ? 0.2 : 0) : 0.1
      if (quality >= (this.best[i]?.quality ?? 0)) this.best[i] = { jpeg: portrait.jpeg, quality }
    })
  }

  results(duo: boolean) {
    const jpeg = (i: number) => this.best[i]?.jpeg ?? ''
    return duo ? [jpeg(0), jpeg(1)] : [jpeg(0)]
  }
}

export function withoutPhoto({ body, face, facing, faceStatus, x }: Frame) {
  return { body, face, facing, faceStatus, x }
}
