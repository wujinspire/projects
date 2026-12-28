import { avatar } from '../src/avatar'
import { coach } from '../src/coach'
import { chart, danceAt, target } from '../src/dance'
import type { Track } from '../src/dance'
import { Partners } from '../src/duo'
import { Judge, nobody, solo } from '../src/score'
import type { Players } from '../src/score'

export function performer(track: Track) {
  const cues = chart(track)
  const model = avatar(document.createElement('canvas'), track.stage)
  const canvas = document.createElement('canvas')
  canvas.width = 800
  canvas.height = 720
  const c = canvas.getContext('2d')!
  function draw(time: number, intro?: 'raise' | 'open') {
    const beat = ((time - 0.055 - track.offset) * track.bpm) / 60
    const i = cues.findIndex((cue) => cue.beat > beat)
    const pose = intro ? target(intro) : danceAt(cues, i < 0 ? cues.length : i, beat)
    c.fillStyle = '#dfd3c4'
    c.fillRect(0, 0, 800, 720)
    c.fillStyle = '#ac9889'
    c.fillRect(0, 590, 800, 130)
    c.save()
    c.translate(400, 620)
    c.scale(-1, 1)
    if (model?.draw(pose, beat, 640, 600, 1)) c.drawImage(model.canvas, -320, -546)
    else coach(c, pose, beat, track.stage)
    c.restore()
  }
  return { canvas, cues, draw, dispose: () => model?.dispose() }
}

export function duet(track: Track) {
  const cues = chart(track)
  const model = avatar(document.createElement('canvas'), track.stage)
  const canvas = document.createElement('canvas')
  canvas.width = 1200
  canvas.height = 720
  const c = canvas.getContext('2d')!
  function draw(time: number, intro?: 'raise' | 'open' | 'p1', lag = 0, missing = 0) {
    c.fillStyle = '#d6d7eb'
    c.fillRect(0, 0, 1200, 720)
    c.fillStyle = '#a7a4c5'
    c.fillRect(0, 570, 1200, 150)
    let rendered = false
    for (const player of [1, 2]) {
      if (player === missing) continue
      const t = time - (player === 2 ? lag : 0)
      const beat = ((t - track.offset - 0.055) * track.bpm) / 60
      const i = cues.findIndex((cue) => cue.beat > beat)
      const step = intro === 'p1' ? (player === 1 ? 'raise' : 'open') : intro
      const pose = step ? target(step) : danceAt(cues, i < 0 ? cues.length : i, beat)
      const scale = player === 1 ? 1 : 0.86
      c.save()
      c.translate(player === 1 ? 900 : 300, player === 1 ? 630 : 600)
      c.scale(-scale, scale)
      if (model && (!rendered || lag || intro === 'p1'))
        rendered = model.draw(pose, beat, 640, 600, 1)
      if (rendered && model) c.drawImage(model.canvas, -320, -546)
      else coach(c, pose, beat, player + 1)
      c.restore()
    }
  }
  return { canvas, cues, draw, dispose: () => model?.dispose() }
}

export async function scan(track: Track, duo = false) {
  const { canvas, cues, draw, dispose } = duo ? duet(track) : performer(track)
  const worker = new Worker(new URL('../src/camera.worker.ts', import.meta.url), { type: 'module' })
  function receive() {
    return new Promise<Players>((resolve, reject) => {
      worker.onerror = (e) => reject(new Error(e.message))
      worker.onmessage = ({ data }) => {
        if (data.error) reject(new Error(data.error))
        else resolve(data === 'ready' ? nobody : [data.frame, data.partner])
      }
    })
  }
  worker.postMessage({ gpu: false })
  await receive()
  const seats = new Partners()
  const judges = duo ? [new Judge(cues, 'relaxed'), new Judge(cues, 'relaxed')] : [new Judge(cues)]
  const mode = duo ? 'duo' : 'solo'
  const fps = 12
  for (let i = 0; i < track.duration * fps; i++) {
    const time = i / fps
    draw(time)
    const image = await createImageBitmap(canvas)
    const now = 1 + time * 1000
    worker.postMessage({ image, time: now, mode }, [image])
    const pair = await receive()
    const people = duo ? seats.place(pair, now) : [solo(pair)]
    judges.forEach((judge, i) => judge.sample(time, people[i].body))
  }
  worker.terminate()
  dispose()
  return judges.map((judge) => {
    judge.advance(Infinity)
    return {
      score: judge.score,
      missed: judge.hits.filter((h) => h.grade === 'MISS').map((h) => cues[h.index].name),
    }
  })
}
