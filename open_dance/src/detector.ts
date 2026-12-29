import { FaceDetector, FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision'
import type { Detection } from '@mediapipe/tasks-vision'

import { candidate, distinct, rememberMs } from './duo'
import type { Candidate } from './duo'
import { faceCropLimit, headCrop } from './portraits'
import { clamp } from './rig'
import { empty, visible } from './score'
import type { Frame, PlayerMode, Players } from './score'

type Input = ImageBitmap | OffscreenCanvas

export class ModelDownloadError extends Error {
  constructor(
    readonly asset: 'model' | 'engine',
    readonly status?: number,
  ) {
    super('Failed to download ' + asset)
  }
}

async function load(path: string) {
  const response = await fetch(path).catch(() => null)
  if (!response?.ok) {
    throw new ModelDownloadError(path.endsWith('.task') ? 'model' : 'engine', response?.status)
  }
  return response
}

export async function detector(gpu = false) {
  const files = await FilesetResolver.forVisionTasks('/vision', true)
  const [wasm, model] = await Promise.all([
    load(files.wasmBinaryPath).then((response) => response.blob()),
    load('/vision/pose-full.task').then((response) => response.arrayBuffer()),
  ])
  files.wasmBinaryPath = URL.createObjectURL(wasm)
  // On iOS Chrome, MediaPipe's canvas fallback tries to access document inside the worker.
  const pose = await PoseLandmarker.createFromOptions(files, {
    canvas: new OffscreenCanvas(1, 1),
    baseOptions: { modelAssetBuffer: new Uint8Array(model), delegate: gpu ? 'GPU' : 'CPU' },
    runningMode: gpu ? 'VIDEO' : 'IMAGE',
    minPosePresenceConfidence: gpu ? 0.3 : 0.5,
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
  const lastPortrait = [-Infinity, -Infinity]
  const portraits = [new OffscreenCanvas(112, 112), new OffscreenCanvas(112, 112)]
  const faces = [empty, empty]

  async function portrait(i: number, source: Input, x: number, y: number, size: number) {
    const canvas = portraits[i]
    const side = canvas.width
    const ctx = canvas.getContext('2d')!
    ctx.setTransform(-1, 0, 0, 1, side, 0)
    ctx.clearRect(0, 0, side, side)
    const left = clamp(x - size / 2, 0, source.width - size)
    const top = clamp(y - size / 2, 0, source.height - size)
    ctx.drawImage(source, left, top, size, size, 0, 0, side, side)
    const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.8 })
    ctx.clearRect(0, 0, side, side)
    if (blob.type !== 'image/jpeg' || blob.size > 15000) return ''
    return (
      'data:image/jpeg;base64,' +
      btoa(String.fromCharCode(...new Uint8Array(await blob.arrayBuffer())))
    )
  }

  function locate(image: Input, now: number) {
    return !gpu && current === 'auto'
      ? pose.detect(image).landmarks
      : pose.detectForVideo(image, now).landmarks
  }

  function bodies(image: Input, now: number) {
    return distinct(locate(image, now).map((p) => candidate(p, image.width, image.height)))
  }

  function detectPair(image: Input, now: number) {
    const started = performance.now()
    const { width, height } = image
    const found = bodies(image, now)
    if (found.length === 2) {
      pairUntil = now + rememberMs
      // A side crop changes the video tracker's reference frame. Allow brief self-recovery.
      if (current === 'duo') nextScan = now + 210
    }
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
    const delay = recovering ? 135 : current === 'duo' ? 760 : 260
    nextScan = pair.length === 2 ? now : now + (performance.now() - started) + delay
    return pair
  }

  function detectFaces(
    image: Input,
    view: Input,
    people: (Candidate | null)[],
    now: number,
    photos: boolean,
  ) {
    const { width, height } = view
    // Tall phone frames are center-cropped for pose detection. Keep the full head for photos.
    const offset = (image.height - height) / 2
    const missing = photos ? people.every((p) => !p) : people.some((p) => !p)
    const full = face && missing ? face.detect(view).detections : []
    return people.map(async (person, i) => {
      const other = people[1 - i]
      const limit =
        person && other
          ? faceCropLimit(person.nose, other.nose, width, height)
          : Math.max(width, height)
      let match: Detection | undefined
      let left = 0,
        top = 0,
        scale = 1
      if (person) {
        const { nose } = person
        if ((nose.visibility ?? 0) < 0.45) return {}
        const size = Math.min(Math.max(width * person.size * 1.05, height * 0.17), limit)
        if (size < 22) return {}
        left = nose.x * width - size / 2
        top = nose.y * height - size / 2
        scale = size / crop.width
        if (face) {
          pen.clearRect(0, 0, 192, 192)
          pen.drawImage(image, left, top + offset, size, size, 0, 0, 192, 192)
          match = face
            .detect(crop)
            .detections.find(
              ({ keypoints }) => Math.hypot(keypoints[2].x - 0.5, keypoints[2].y - 0.5) < 0.32,
            )
          if (!match && !other && size > height * 0.55) {
            const faces = face.detect(view).detections
            const hit = faces[0]?.keypoints[2]
            if (faces.length === 1 && Math.hypot(hit.x - nose.x, hit.y - nose.y) < 0.14) {
              match = faces[0]
              left = top = 0
              scale = 1
            }
          }
        }
      } else {
        match = full.find(({ keypoints }) => {
          const x = keypoints[2].x
          return (x > 0.5 ? 0 : 1) === i && (!other || Math.abs(other.nose.x - x) > 0.12)
        })
        if (other || full.length !== (current === 'duo' ? 2 : 1)) return { match }
      }
      if (!photos || now - lastPortrait[i] < 1800) return { match }
      const box = match?.boundingBox
      let area = person && headCrop(person, width, height)
      if (box && match) {
        const pixels = box.width * scale
        const confidence = match.categories[0].score
        if (pixels >= 12)
          area = {
            x: left + (box.originX + box.width * 0.5) * scale,
            y: top + (box.originY + box.height * 0.44) * scale,
            extent: 1.48 * Math.max(box.width, box.height) * scale,
            quality: confidence + Math.min(100, pixels) * 0.001,
          }
      }
      if (!area) return { match }
      const { x, extent, quality } = area
      const y = area.y + offset
      if (Math.min(x, y, width - x, image.height - y) < extent * 0.28) return { match }
      const size = Math.min(extent, width, image.height, limit)
      const jpeg = await portrait(i, image, x, y, size).catch(() => '')
      if (jpeg) lastPortrait[i] = now
      return { match, photo: jpeg ? { jpeg, quality } : undefined }
    })
  }

  return async function detect(
    image: ImageBitmap,
    now: number,
    mode: PlayerMode,
    photos = false,
  ): Promise<Players> {
    const started = performance.now()
    if (mode !== current) {
      current = mode
      narrow = false
      nextScan = 0
      // Rebuilding the GPU graph on the first beat can stall the camera for several seconds.
      if (!gpu) {
        await pose.setOptions({
          runningMode: mode === 'auto' ? 'IMAGE' : 'VIDEO',
          numPoses: mode === 'solo' ? 1 : 2,
          minPoseDetectionConfidence: mode === 'solo' ? 0.5 : 0.35,
          minPosePresenceConfidence: mode === 'duo' ? 0.3 : 0.5,
        })
      }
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
      const whole = bodies(image, now + 3)
      if (whole.length >= pair.length) {
        pair = whole
        view = image
      }
    }
    const people = [pair[0] ?? null, pair[1] ?? null]
    if (pair.length === 1 && pair[0].x >= 0.5) people.reverse()
    const shots: Frame['portrait'][] = []
    if ((face || photos) && now - lastFace > (photos && mode !== 'auto' ? 840 : 280)) {
      const matches = await Promise.all(detectFaces(image, view, people, now, photos))
      lastFace = now + (performance.now() - started)
      for (const [i, result] of matches.entries()) {
        const { match } = result
        if ('photo' in result) shots[i] = result.photo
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
        portrait: shots[i],
      }
    }) as Players
  }
}
