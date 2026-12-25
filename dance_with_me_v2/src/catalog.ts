import type { Track } from './dance'
import tracks from './tracks.json'

export const songs: Track[] = tracks
export const levels = ['全部难度', '入门', '进阶', '挑战']
export const code = (n: number) => String(n).padStart(2, '0')
export const music = (song: Track) => '/music/' + code(song.id) + '.mp3'
export const artwork = (song: Track) => '/art/' + code(song.id) + '.webp'
export const stage = (song: Track) => '/art/stage' + song.stage + '.webp'
export const best = (song: Track) => Number(localStorage.getItem('best-' + song.id) || 0)
export const clock = (seconds: number) =>
  Math.floor(seconds / 60) + ':' + code(Math.floor(seconds % 60))

export function playMusic(audio: HTMLAudioElement, retry = false) {
  if (audio.error || (retry && audio.readyState < audio.HAVE_FUTURE_DATA)) {
    const { currentTime, playbackRate } = audio
    audio.load()
    audio.currentTime = currentTime
    audio.playbackRate = playbackRate
  }
  return audio.play()
}
