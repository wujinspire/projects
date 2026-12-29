import { Partners, rememberMs } from './duo'
import type { Candidate } from './duo'
import { t } from './i18n'
import { solo } from './score'
import type { Frame, Mark, Players } from './score'

export function validPortrait(src: unknown): src is string {
  return (
    typeof src === 'string' &&
    src.length <= 20_024 &&
    /^data:image\/jpeg;base64,[a-zA-Z0-9+/]+=*$/.test(src)
  )
}

export function portraitNotice(photos: string[], privateOnly: boolean) {
  const missing = photos.indexOf('')
  if (missing >= 0) {
    const player = photos[1 - missing] ? 'P' + (missing + 1) + ' ' : ''
    return player + t('No clear photo captured', '未拍到清晰头像')
  }
  return privateOnly ? t('Photos shown only on your phone', '头像仅在手机显示') : ''
}

export function faceCropLimit(nose: Mark, neighbor: Mark, width: number, height: number) {
  // Keep the other face outside the square even for dancers of different heights.
  const dx = Math.abs(nose.x - neighbor.x) * width
  const dy = Math.abs(nose.y - neighbor.y) * height
  return Math.max(dx, dy) / 0.72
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

type OpeningPhoto = {
  x: number
  time: number
  facing: boolean
  portrait: NonNullable<Frame['portrait']>
}

export class RoundPortraits {
  private seats = new Partners('portrait')
  private best: Frame['portrait'][] = []
  private opening: (OpeningPhoto | undefined)[] = []
  private duo = false

  // Cameras can send the first photos before either player's position is confirmed.
  private takeOpeningPhotos(players: Players, now: number) {
    players.forEach(({ x, facing, portrait }, i) => {
      const first = this.opening[i]
      const nearby = first && x !== undefined && Math.abs(first.x - x) <= 0.12
      if (!nearby || now - first.time > rememberMs) this.opening[i] = undefined
      if (x !== undefined && portrait && validPortrait(portrait.jpeg))
        this.opening[i] = { x, time: now, facing, portrait }
    })
  }

  observe(players: Players, duo: boolean, now: number) {
    if (this.duo !== duo) {
      this.duo = duo
      this.best = []
      if (!duo) {
        this.seats = new Partners('portrait')
        this.opening = []
      }
    }
    const both = players.every((p) => p.body)
    if (both) this.takeOpeningPhotos(players, now)
    else this.opening.length = 0
    const facesOnly = players.every((p) => !p.body && p.face)
    const seats = (duo || both) && !facesOnly ? this.seats.place(players, now) : players
    const frames = duo ? seats : [solo(players)]
    frames.forEach((frame, i) => {
      const { body, face } = frame
      const slot = players.indexOf(frame)
      const first = duo && body ? this.opening[slot] : undefined
      if (first) this.opening[slot] = undefined
      const { portrait, facing } = first ?? frame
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
