import type { Track } from './dance'
import { chinese } from './i18n'
import type { Scoring } from './score'
import tracks from './tracks.json'

export const songs: Track[] = tracks
export const levels = chinese
  ? ['全部难度', '入门', '进阶', '挑战']
  : ['All levels', 'Easy', 'Medium', 'Hard']
export const code = (n: number) => String(n).padStart(2, '0')
export const music = (song: Track) =>
  '/music/' + code(song.id) + '.mp3?v=' + [song.duration, song.bpm, song.offset].join('-')
export const artwork = (song: Track) => '/art/' + code(song.id) + '.webp'
export const stage = (song: Track) =>
  '/art/stage' + (song.id >= 51 ? song.id : song.stage) + '.webp'
export const bestKey = (song: Track, scoring: Scoring) =>
  (scoring === 'strict' ? 'best-' : 'best-relaxed-') + song.id
export const best = (song: Track, scoring: Scoring) =>
  Number(localStorage.getItem(bestKey(song, scoring)) || 0)
export const personalBest = (song: Track) => Math.max(best(song, 'relaxed'), best(song, 'strict'))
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
