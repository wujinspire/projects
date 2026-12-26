import { FaceDetector, FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision'

import { candidate, distinct, rememberMs } from './duo'
import type { Candidate } from './duo'
import { empty, visible } from './score'
import type { Frame, PlayerMode, Players } from './score'

type Input = ImageBitmap | OffscreenCanvas

export class ModelDownloadError extends Error {}

async function load(path: string) {
  const response = await fetch(path).catch(() => null)
  if (!response?.ok) {
    const name = path.endsWith('.task') ? '动作模型' : '识别引擎'
    const reason = response ? 'HTTP ' + response.status : '请检查网络'
    throw new ModelDownloadError(name + '下载失败（' + reason + '），请重试')
  }
  return response
}

export async function detector() {
  const files = await FilesetResolver.forVisionTasks('/vision', true)
  const [wasm, model] = await Promise.all([
    load(files.wasmBinaryPath).then((response) => response.blob()),
    load('/vision/pose-full.task').then((response) => response.arrayBuffer()),
  ])
  files.wasmBinaryPath = URL.createObjectURL(wasm)
  // On iOS Chrome, MediaPipe's canvas fallback tries to access document inside the worker.
  const pose = await PoseLandmarker.createFromOptions(files, {
    canvas: new OffscreenCanvas(1, 1),
    baseOptions: { modelAssetBuffer: new Uint8Array(model) },
    runningMode: 'IMAGE',
    numPoses: 2,
    minPoseDetectionConfidence: 0.35,
  })
  // MediaPipe clears ModuleFactory after each task. Load the ES module under a second key.
  files.wasmLoaderPath += '#face'
  let face: FaceDetector | undefined
  let faceStatus: Frame['faceStatus'] = 'loading'
  FaceDetector.createFromOptions(files, {
    canvas: new OffscreenCanvas(1, 1),
    baseOptions: { modelAssetPath: '/vision/face.tflite' },
    minDetectionConfidence: 0.5,
  })
    .then(
      (detector) => {
        face = detector
        faceStatus = undefined
      },
      () => {
        faceStatus = 'unavailable'
      },
    )
    .finally(() => URL.revokeObjectURL(files.wasmBinaryPath))
  const crop = new OffscreenCanvas(192, 192)
  const pen = crop.getContext('2d')!
  const side = new OffscreenCanvas(1, 1)
  const ctx = side.getContext('2d')!
  const center = new OffscreenCanvas(1, 1)
  const focus = center.getContext('2d')!
  let current: PlayerMode = 'auto'
  let nextScan = 0
  let pairUntil = 0
  let narrow = false
  let lastFace = -500
  const faces = [empty, empty]

  function locate(image: Input, now: number) {
    return current === 'auto'
      ? pose.detect(image).landmarks
      : pose.detectForVideo(image, now).landmarks
  }

  function bodies(image: Input, now: number) {
    return distinct(locate(image, now).map((p) => candidate(p, image.width, image.height)))
  }

  function detectPair(image: Input, now: number) {
    const { width, height } = image
    const found = bodies(image, now)
    if (found.length === 2) pairUntil = now + rememberMs
    if (current === 'solo' || found.length === 2 || now < nextScan) return found
    const extra = []
    for (const left of [true, false]) {
      const other = found[0]
      if (other && (left ? other.x < 0.5 : other.x >= 0.5)) continue
      const space = other ? (left ? other.x : 1 - other.x) - other.size * 0.38 : 0.57
      const span = Math.round(width * (narrow ? Math.min(0.57, space) : space))
      const offset = left ? width - span : 0
      if (span < width * 0.2) continue
      if (side.width !== span) side.width = span
      if (side.height !== height) side.height = height
      ctx.drawImage(image, -offset, 0)
      for (const marks of locate(side, now + (left ? 1 : 2))) {
        if ([0, 11, 12, 23, 24].some((i) => marks[i].x < 0 || marks[i].x > 1)) continue
        const full = marks.map((p) => ({
          ...p,
          x: (offset + p.x * span) / width,
          visibility: p.x < 0 || p.x > 1 ? 0 : p.visibility,
        }))
        const item = candidate(full, width, height)
        if (!item || (!other && (left ? item.x >= 0.5 : item.x < 0.5))) continue
        const { leftArm, rightArm } = item.body
        if (other) {
          const relative = item.size / other.size
          const close = Math.abs(other.x - item.x) < other.size * 0.9
          if (relative < 0.4 || (close && (relative < 0.6 || leftArm[0].x > rightArm[0].x)))
            continue
        }
        if (visible(leftArm) || visible(rightArm)) extra.push(item)
      }
    }
    const pair = distinct([...found, ...extra])
    if (pair.length < 2) narrow = !narrow
    else pairUntil = now + rememberMs
    const recovering = current === 'duo' && found.length === 1 && now < pairUntil
    nextScan = pair.length === 2 ? now : now + (recovering ? 135 : 260)
    return pair
  }

  function detectFaces(image: Input, people: (Candidate | null)[]) {
    const { width, height } = image
    const full = people.some((person) => !person) ? face!.detect(image).detections : []
    return people.map((person, i) => {
      const nose = person?.nose
      if (person && nose && (nose.visibility ?? 0) > 0.45) {
        const size = Math.max(width * person.size * 1.05, height * 0.17)
        pen.clearRect(0, 0, 192, 192)
        pen.drawImage(
          image,
          nose.x * width - size / 2,
          nose.y * height - size / 2,
          size,
          size,
          0,
          0,
          192,
          192,
        )
        return face!
          .detect(crop)
          .detections.find((d) => Math.hypot(d.keypoints[2].x - 0.5, d.keypoints[2].y - 0.5) < 0.32)
      }
      const other = people[1 - i]
      return full.find(({ keypoints }) => {
        const x = keypoints[2].x
        return (x > 0.5 ? 0 : 1) === i && (!other || Math.abs(other.nose.x - x) > 0.12)
      })
    })
  }

  return async function detect(
    image: ImageBitmap,
    now: number,
    mode: PlayerMode,
  ): Promise<Players> {
    if (mode !== current) {
      current = mode
      narrow = false
      nextScan = 0
      await pose.setOptions({
        runningMode: mode === 'auto' ? 'IMAGE' : 'VIDEO',
        numPoses: mode === 'solo' ? 1 : 2,
        minPoseDetectionConfidence: mode === 'solo' ? 0.5 : 0.35,
        minPosePresenceConfidence: mode === 'duo' ? 0.3 : 0.5,
      })
    }
    let view: Input = image
    if (mode !== 'solo' && image.height > image.width * 1.4) {
      // Keep both sides of tall phone frames while making distant dancers larger for inference.
      const height = Math.round(image.width * 1.2)
      if (center.width !== image.width) center.width = image.width
      if (center.height !== height) center.height = height
      focus.drawImage(image, 0, (height - image.height) / 2)
      view = center
    }
    let pair = detectPair(view, now)
    if (mode === 'auto' && view !== image && pair.length < 2) {
      const whole = bodies(image, now)
      if (whole.length >= pair.length) {
        pair = whole
        view = image
      }
    }
    const people = [pair[0] ?? null, pair[1] ?? null]
    if (pair.length === 1 && pair[0].x >= 0.5) people.reverse()
    if (face && now - lastFace > 280) {
      lastFace = now
      const matches = detectFaces(view, people)
      for (const [i, match] of matches.entries()) {
        let facing = false
        if (match) {
          const [l, r, n] = match.keypoints
          facing = Math.abs(n.x - (l.x + r.x) / 2) < Math.abs(r.x - l.x) * 0.36
        }
        faces[i] = { body: null, face: !!match, facing, x: people[i]?.x }
      }
    }
    return people.map((p, i) => {
      const recent = faces[i]
      const same = p ? Math.abs((recent.x ?? -1) - p.x) < 0.15 : recent.x === undefined
      return {
        body: p?.body ?? null,
        x: p?.x,
        face: same && recent.face,
        facing: same && recent.facing,
        faceStatus,
      }
    }) as Players
  }
}
