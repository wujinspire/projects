import { coach } from '../src/coach'
import { chart, danceAt, target } from '../src/dance'
import type { Track } from '../src/dance'
import { empty, Judge } from '../src/score'
import type { Frame } from '../src/score'

export function performer(track: Track) {
  const cues = chart(track)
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
    coach(c, pose, beat, track.stage)
    c.restore()
  }
  return { canvas, cues, draw }
}

export async function scan(track: Track) {
  const { canvas, cues, draw } = performer(track)
  const worker = new Worker(new URL('../src/camera.worker.ts', import.meta.url), { type: 'module' })
  function receive() {
    return new Promise<Frame>((resolve, reject) => {
      worker.onerror = (e) => reject(new Error(e.message))
      worker.onmessage = ({ data }) => {
        if (data === 'error') reject(new Error('Vision model failed to load'))
        else resolve(data === 'ready' ? empty : data.frame)
      }
    })
  }
  await receive()
  const judge = new Judge(cues)
  const fps = 12
  for (let i = 0; i < track.duration * fps; i++) {
    const time = i / fps
    draw(time)
    const image = await createImageBitmap(canvas)
    worker.postMessage({ image, time: 1 + time * 1000 }, [image])
    judge.sample(time, (await receive()).body)
  }
  worker.terminate()
  judge.advance(Infinity)
  return {
    score: judge.score,
    missed: judge.hits.filter((h) => h.grade === 'MISS').map((h) => cues[h.index].name),
  }
}
