import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'

const photo = '.studio/pose.jpg'
const video = '.studio/pose.y4m'
const hash = 'c8a830ed683c0276d713dd5aeda28f415f10cd6291972084a40d0d8b934ed62b'

export default async function prepareCamera() {
  await mkdir('.studio', { recursive: true })
  const url = 'https://storage.googleapis.com/mediapipe-assets/pose.jpg'
  const data = existsSync(photo)
    ? await readFile(photo)
    : new Uint8Array(await (await fetch(url)).arrayBuffer())
  if (createHash('sha256').update(data).digest('hex') !== hash) {
    throw new Error('Unexpected MediaPipe camera fixture')
  }
  if (!existsSync(photo)) await writeFile(photo, data)
  execFileSync('ffmpeg', [
    '-loglevel',
    'error',
    '-y',
    '-loop',
    '1',
    '-i',
    photo,
    '-vf',
    'scale=960:640',
    '-pix_fmt',
    'yuv420p',
    '-t',
    '1',
    '-r',
    '12',
    video,
  ])
}
