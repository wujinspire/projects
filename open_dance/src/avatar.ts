import { Matrix4, OrthographicCamera, Quaternion, Scene, Vector3, WebGLRenderer } from 'three'
import type { BufferGeometry, Group } from 'three'

import { inks, Part } from './cel'
import { outfit } from './coach'
import { belt, hand, helmet, pants, sleeve, sneaker, torso } from './costume'
import type { Point, Pose } from './dance'
import { clamp } from './rig'

const point = (p: Point) => new Vector3(p.x, -p.y, p.z ?? 0)
const between = (a: Vector3, b: Vector3) => a.clone().sub(b).normalize()

function orient(part: Group, origin: Vector3, up: Vector3, axis: Vector3) {
  const forward = new Vector3().crossVectors(axis, up).normalize()
  const right = new Vector3().crossVectors(up, forward)
  part.position.copy(origin)
  part.quaternion.setFromRotationMatrix(new Matrix4().makeBasis(right, up, forward))
}

export function avatar(canvas: HTMLCanvasElement, skin: number) {
  const context = canvas.getContext('webgl2', {
    alpha: true,
    antialias: true,
    powerPreference: 'low-power',
  })
  if (!context) return null
  const renderer = new WebGLRenderer({ canvas, context, alpha: true, antialias: true })
  const camera = new OrthographicCamera(-320, 320, 560, -80, 1, 2000)
  camera.position.z = 900
  const scene = new Scene()
  const materials = inks()
  const palette = outfit(skin)
  const head = helmet(palette)
  const jacket = torso(palette)
  const waist = belt(palette)
  scene.add(head, jacket, waist)
  const sides = [-1, 1].map((s) => {
    const { upper, lower } = sleeve(palette, s)
    const { palm, index, thumb, fingers, heart } = hand(palette, s)
    const { thigh, shin } = pants(palette, s)
    const foot = sneaker(palette)
    scene.add(upper, lower, palm, thigh, shin, foot)

    return (pose: Pose) => {
      const { shoe, glove } = pose.details![s < 0 ? 'left' : 'right']
      const [hip, knee, ankle] = (s < 0 ? pose.leftLeg : pose.rightLeg).map(point)
      const femur = between(hip, knee)
      const tibia = between(knee, ankle)
      const across = new Vector3().crossVectors(femur, tibia).normalize()
      orient(thigh, hip, femur, across)
      orient(shin, knee, tibia, across)
      foot.position.copy(ankle)
      foot.rotation.set(shoe.pitch, shoe.yaw, 0, 'YXZ')

      const [shoulder, elbow, wrist] = (s < 0 ? pose.leftArm : pose.rightArm).map(point)
      const arm = between(shoulder, elbow)
      const forearm = between(elbow, wrist)
      const right = point(glove.axis)
      orient(upper, shoulder, arm, right)
      // Transport the sleeve frame through the hinge, even when the hand points at the camera.
      right.applyQuaternion(new Quaternion().setFromUnitVectors(arm, forearm))
      orient(lower, elbow, forearm, right)
      palm.position.copy(wrist)
      palm.quaternion.copy(lower.quaternion)
      palm.rotateZ(-s * glove.bend)
      palm.rotateY(s * (1 - glove.roll) * Math.PI * 0.5)
      fingers.rotation.x = -2.12 * glove.grip
      index.rotation.x = -2.02 * glove.grip + 1.98 * glove.point + 1.48 * glove.heart
      index.rotation.z = s * (-0.18 + glove.grip * 0.16 + glove.heart * 0.54)
      thumb.rotation.z = s * (-0.63 + glove.grip * 1.49)
      thumb.rotation.x = -0.46 - glove.grip * 0.48
      heart.visible = glove.heart > 0.01
      heart.quaternion.copy(palm.quaternion).invert()
      heart.scale.setScalar(Math.max(0.01, glove.heart))
    }
  })
  const parts: Part[] = []
  scene.traverse((item) => {
    if (item instanceof Part) parts.push(item)
  })
  const meshes: BufferGeometry[] = parts.map((part) => part.finish(materials))

  function draw(pose: Pose, beat: number, w: number, h: number, scale: number) {
    if (!w || !h || !pose.details || context!.isContextLost()) return false
    if (canvas.width !== w || canvas.height !== h) {
      renderer.setSize(w, h, false)
      camera.left = -w / (scale * 2)
      camera.right = -camera.left
      camera.top = (h * 0.54) / scale + 222
      camera.bottom = camera.top - h / scale
      camera.updateProjectionMatrix()
    }
    const { hips, chest, face, nod } = pose.details
    const left = point(pose.leftLeg[0]),
      right = point(pose.rightLeg[0])
    const base = left.clone().lerp(right, 0.5)
    const a = point(pose.leftArm[0]),
      b = point(pose.rightArm[0])
    const neck = a.clone().lerp(b, 0.5)
    orient(jacket, base, between(neck, base), new Vector3(Math.cos(chest), 0, -Math.sin(chest)))
    waist.position.copy(base)
    waist.rotation.set(0, hips, Math.asin((right.y - left.y) / 60), 'ZYX')
    head.position.copy(point(pose.head))
    head.rotation.set(nod, face, -pose.tilt * 0.66 - Math.sin(beat * Math.PI) * 0.052, 'ZYX')
    const blink = clamp(Math.abs(((beat + 32.14) % 8) - 0.32) * 7.5)
    materials.blink.value = blink * blink * (3 - 2 * blink)
    for (const update of sides) update(pose)
    renderer.render(scene, camera)
    return true
  }

  function dispose() {
    for (const mesh of meshes) mesh.dispose()
    materials.color.dispose()
    materials.line.dispose()
    renderer.dispose()
    renderer.forceContextLoss()
  }

  return { canvas, skin, draw, dispose }
}
