import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises'

const folder = 'public/vision'
const origin = 'https://storage.googleapis.com/mediapipe-models'
const models = [
  [
    'pose-full.task',
    'pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
    '5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1',
  ],
  [
    'face.tflite',
    'face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite',
    'b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f',
  ],
]

await mkdir(folder, { recursive: true })
for (const suffix of ['js', 'wasm']) {
  const file = 'vision_wasm_module_internal.' + suffix
  await copyFile('node_modules/@mediapipe/tasks-vision/wasm/' + file, folder + '/' + file)
}
for (const [file, path, hash] of models) {
  const dest = folder + '/' + file
  const data = existsSync(dest)
    ? await readFile(dest)
    : new Uint8Array(await (await fetch(origin + '/' + path)).arrayBuffer())
  if (createHash('sha256').update(data).digest('hex') !== hash) {
    throw new Error('Unexpected model contents in ' + dest)
  }
  if (!existsSync(dest)) await writeFile(dest, data)
}

const credits = [
  'Open Dance · Motion data, third-party software and fonts',
  'Data used in this project was obtained from mocap.cs.cmu.edu. ' +
    'The database was created with funding from NSF EIA-0196217.',
  'BVH conversion by Bruce Hahne · https://github.com/una-dinosauria/cmu-mocap',
]
for (const path of [
  'react/LICENSE',
  'react-dom/LICENSE',
  'scheduler/LICENSE',
  'qrcode/license',
  'three/LICENSE',
  'dijkstrajs/LICENSE.md',
  'lucide-react/LICENSE',
  '@fontsource/barlow-condensed/LICENSE',
  '@fontsource/space-grotesk/LICENSE',
  '@vercel/functions/LICENSE',
]) {
  if (path.startsWith('@vercel/')) credits.push('@mediapipe/tasks-vision · Apache-2.0')
  credits.push(path, (await readFile('node_modules/' + path, 'utf8')).trim())
}
await writeFile(folder + '/credits.txt', credits.join('\n\n'))
