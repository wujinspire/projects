type AudioState = Pick<
  HTMLAudioElement,
  'currentTime' | 'paused' | 'seeking' | 'playbackRate' | 'readyState'
>

// Smooth the browser's stepped audio clock for drawing. Scoring always uses the source time.
export class MusicClock {
  private stamp = -Infinity
  private previous = 0
  private shown = 0

  read(audio: AudioState, now: number) {
    const { currentTime, playbackRate, paused, seeking, readyState } = audio
    const dt = (now - this.stamp) / 1000
    const projected = this.shown + dt * playbackRate
    const error = currentTime - projected
    const reset =
      paused ||
      seeking ||
      readyState < 3 ||
      dt <= 0 ||
      dt > 0.12 ||
      currentTime < this.previous ||
      Math.abs(error) > 0.09
    this.previous = currentTime
    this.stamp = now
    if (reset || !currentTime) this.shown = currentTime
    else {
      const next = projected + error * (1 - Math.exp(-dt / 0.065))
      this.shown = Math.max(this.shown, Math.min(next, currentTime + 0.032 * playbackRate))
    }
    return this.shown
  }
}
