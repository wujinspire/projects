import { FaceDetector, FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision'

import { readBody } from './score'
import type { Frame } from './score'

async function load(path: string) {
  const response = await fetch(path)
  if (!response.ok) throw new Error('Failed to load ' + path)
  return response
}

export async function detector() {
  const files = await FilesetResolver.forVisionTasks('/vision', true)
  const [wasm, model] = await Promise.all([
    load(files.wasmBinaryPath).then((response) => response.blob()),
    load('/vision/pose-full.task').then((response) => response.arrayBuffer()),
  ])
  files.wasmBinaryPath = URL.createObjectURL(wasm)
  const pose = await PoseLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetBuffer: new Uint8Array(model) },
    runningMode: 'VIDEO',
    minPoseDetectionConfidence: 0.5,
  })
  // MediaPipe clears ModuleFactory after each task. Load the ES module under a second key.
  files.wasmLoaderPath += '#face'
  let face: FaceDetector | undefined
  let faceStatus: Frame['faceStatus'] = 'loading'
  FaceDetector.createFromOptions(files, {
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
  let lastFace = -500
  let found = false
  let facing = false

  return function detect(image: ImageBitmap, now: number): Frame {
    const { width, height } = image
    const marks = pose.detectForVideo(image, now).landmarks[0] ?? []
    const body = readBody(marks, width, height)
    const nose = marks[0]
    if (face && now - lastFace > 280) {
      lastFace = now
      if (nose && nose.visibility > 0.45) {
        const size = Math.max(width * Math.abs(marks[11].x - marks[12].x) * 1.3, height * 0.24)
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
      }
      const match = face.detect(nose && nose.visibility > 0.45 ? crop : image).detections[0]
      found = Boolean(match)
      facing = false
      if (match) {
        const [l, r, n] = match.keypoints
        facing = Math.abs(n.x - (l.x + r.x) / 2) < Math.abs(r.x - l.x) * 0.36
      }
    }
    return { body, face: found, facing, faceStatus }
  }
}
