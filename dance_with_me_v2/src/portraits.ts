import { Partners } from './duo'
import { solo } from './score'
import type { Frame, Players } from './score'

export function validPortrait(src: unknown): src is string {
  return (
    typeof src === 'string' &&
    src.length <= 20_024 &&
    /^data:image\/jpeg;base64,[a-zA-Z0-9+/]+=*$/.test(src)
  )
}

export class RoundPortraits {
  private seats = new Partners()
  private best: Frame['portrait'][] = []

  observe(players: Players, duo: boolean, now: number) {
    const frames = duo ? this.seats.place(players, now) : [solo(players)]
    frames.forEach(({ body, face, facing, portrait }, i) => {
      if (!body || !face || !portrait || !validPortrait(portrait.jpeg)) return
      if (portrait.jpeg === this.best[1 - i]?.jpeg) return
      const quality = portrait.quality + (facing ? 0.3 : 0)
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
