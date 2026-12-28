import type { Limb, Point, Pose } from './dance'
import { mid } from './dance'
import type { Glove, Shoe } from './rig'
import { clamp } from './rig'
import { visible, visibleTorso } from './score'

type Pen = CanvasRenderingContext2D
export const coachWidth = 708
export type Palette = [main: string, shade: string, light: string, accent: string, sleeve?: string]
const ink = '#16112e'
const ivory = '#fff9e9'
const aqua = '#55fff8'
const palettes: Palette[] = [
  ['#ffcc16', '#f67b02', '#fff58b', '#f44a2e', '#ff9e62'],
  ['#46f6dc', '#0997b8', '#dafffc', '#ff5093'],
  ['#ff618a', '#bc206b', '#ffd7bc', '#a17fff'],
  ['#ba91ff', '#6135d6', '#f9deff', '#00cbbd'],
  ['#3ddfb8', '#609f0d', '#f4ffab', '#ff7822'],
]

const shapes = new Map<string, Path2D>()

export const outfit = (skin: number) => palettes[(skin - 1) % palettes.length]

function path(c: Pen, d: string, fill: string | CanvasGradient, border = 0, color = ink) {
  let line = shapes.get(d)
  if (!line) {
    line = new Path2D(d)
    shapes.set(d, line)
  }
  c.fillStyle = fill
  c.fill(line)
  if (border) {
    c.strokeStyle = color
    c.lineWidth = border
    c.stroke(line)
  }
}

function ellipse(
  c: Pen,
  x: number,
  y: number,
  w: number,
  h: number,
  color: string | CanvasGradient,
) {
  c.beginPath()
  c.ellipse(x, y, w, h, 0, 0, Math.PI * 2)
  c.fillStyle = color
  c.fill()
}

function segment(c: Pen, from: Point, to: Point, length: number) {
  c.save()
  c.translate(from.x, from.y)
  c.rotate(Math.atan2(from.x - to.x, to.y - from.y))
  c.scale(1, Math.hypot(to.x - from.x, to.y - from.y) / length)
}

function pants(
  c: Pen,
  [hip, knee, foot]: Limb,
  side: number,
  [main, , , accent]: Palette,
  shoe?: Shoe,
) {
  ellipse(c, knee.x, knee.y, 30, 30, ink)
  ellipse(c, knee.x, knee.y, 27, 27, '#393060')
  segment(c, hip, knee, 110)
  c.scale(side, 1)
  path(
    c,
    'M-29 -22 Q7 -38 29 -20 L38 24 34 41 39 74 31 89 32 111 Q10 147 -27 119 L-33 59Z',
    '#322a55',
    4,
  )
  path(c, 'M-29 -18L-4 0 12 8 -9 8 -6 65 18 98 -9 84 -25 113 -31 54Z', '#201c3e')
  path(c, 'M10 -15L27 -17 34 18 25 11 28 39 19 46Z', '#514475')
  path(c, 'M9 39L36 31 38 72 10 79Z', '#4f406c', 3)
  path(c, 'M7 38L37 30 38 43 15 52 8 49Z', '#73609b', 3)
  path(c, 'M19 53L25 51 26 72 20 73Z', main)
  path(c, 'M30 -13L34 17 30 14 24 -11Z', accent)
  c.restore()
  segment(c, knee, foot, 110)
  c.scale(side, 1)
  path(
    c,
    'M-28 -3L-35 13 -30 29 -29 67 -21 97 20 100 31 79 29 50 37 15 30 -9Q21 -26 -17 -18',
    '#393060',
    4,
  )
  path(c, 'M-22 -10L8 3 -20 2 8 18 -7 23 -1 62 18 88 -20 92 -30 25 -31 15Z', '#211b42')
  path(c, 'M13 -14L28 -8 33 14 25 41 18 23 23 19 15 16 10 -4Z', '#615080')
  path(c, 'M22 49L30 38 25 70 12 81Z', '#8875ae')
  path(c, 'M-24 77L20 89 24 107 -19 107Z', ink)
  path(c, 'M-22 87L22 96 22 102 -22 95Z', main)
  c.restore()
  c.save()
  c.translate(foot.x, foot.y)
  const direction = Math.sin(shoe?.yaw ?? side)
  const profile = Math.abs(direction)
  const pitch = shoe?.pitch ?? 0
  c.rotate(pitch * direction)
  if (profile < 0.3) {
    const back = shoe?.yaw !== undefined && Math.cos(shoe.yaw) < 0
    c.translate(direction * 12, 0)
    path(c, 'M-22 -13 Q0 -6 22 -13 L28 18 Q33 37 0 36 Q-33 37 -28 18Z', ivory, 4)
    path(c, 'M-27 21Q0 27 27 21L27 29Q1 40 -27 30Z', back ? accent : ivory, 3)
    path(c, 'M-18 -5Q0 1 18 -5L15 14Q0 10 -15 14Z', back ? main : '#aea8cb')
    if (!back) path(c, 'M-10 2H10 M-10 7H10', 'transparent', 3)
    c.restore()
    return
  }
  c.scale(Math.sign(direction) * (0.58 + 0.42 * profile), 1)
  path(c, 'M-21 -13Q-5 -3 19 -11L29 6Q55 11 52 29L47 35 -24 35Q-32 30 -21 -13Z', ivory, 4)
  path(c, 'M-20 -7L-9 -4 -12 11 16 16 25 21 -24 21Z', '#a299c1')
  path(c, 'M-25 20Q12 25 51 20L51 30Q24 38 -26 32Z', ivory, 3)
  path(c, 'M-20 1L-11 3 -6 14 17 4 1 18 -16 17Z', accent)
  path(c, 'M7 -1L22 -4 24 0 9 3ZM12 5L27 2 29 6 15 9Z', ink)
  path(c, 'M-20 25L-6 26 -5 30 -20 29Z', main)
  c.restore()
}

function jacket(c: Pen, pose: Pose, [main, shade, light, accent]: Palette) {
  const neck = mid(pose.leftArm[0], pose.rightArm[0])
  const hip = mid(pose.leftLeg[0], pose.rightLeg[0])
  segment(c, neck, hip, 132)
  const yaw = pose.details?.chest ?? 0
  const front = Math.cos(yaw)
  const side = Math.sin(yaw)
  c.scale(0.67 + 0.33 * Math.abs(front), 1)
  path(c, 'M-46 72L46 69 56 147Q13 160 -53 146Z', '#2e254e', 4)
  path(c, 'M-52 110L50 114 49 133 -51 128Z', ink, 3)
  path(c, 'M-13 115L13 116 12 130 -15 129Z', '#a399bb')
  path(c, 'M-9 118L8 119 7 127 -10 126Z', ink)
  path(c, 'M-39 125L-23 125 -18 168 -30 187Z', ink, 3)
  path(c, 'M-35 146L-24 145 -22 153 -33 155Z', accent)
  if (front < 0.28) {
    path(c, 'M-48 -15Q-5 -37 48 -13L55 105Q13 123 -54 105Z', main, 4)
    path(c, 'M-48 42L-17 80L-7 73L43 94L48 107Q-4 120 -54 104Z', shade)
    path(c, 'M-54 86Q-5 105 54 87L56 104Q12 123 -54 105Z', shade, 3)
    c.save()
    c.translate(-side * 36, 0)
    c.scale(0.24 + 0.76 * Math.max(0, -front), 1)
    path(c, 'M-35 32L-6 26 3 41 18 27 35 34 24 75 -22 75Z', ink, 3)
    path(c, 'M-7 38L18 37 4 49 15 50 -9 69 -2 55 -17 54Z', light)
    path(c, 'M-47 -21 Q0 -42 48 -21Q43 19 0 31Q-46 13 -47 -21Z', shade, 4)
    path(c, 'M-27 0Q7 19 34 -6Q19 17 -2 19Z', accent)
    c.restore()
    c.restore()
    return
  }
  c.translate(side * 7, 0)
  path(c, 'M-47 -9Q0 -40 45 -13L41 104Q-1 121 -44 106Z', '#211f33', 4)
  path(c, 'M-28 56L28 78 -8 75 23 91 -30 86Z', '#403852')
  path(c, 'M-22 0Q-18 49 20 11', 'transparent', 3, '#ffcf41')
  path(c, 'M-9 38L9 35 1 47 10 46 -9 63 -4 51 -11 51Z', ivory)
  for (const side of [-1, 1]) {
    c.save()
    c.scale(side, 1)
    path(c, 'M12 -19Q41 -27 61 1L50 39 61 76 54 84 58 106 20 115 14 79 27 22Z', main, 4)
    path(c, 'M24 27L43 43 28 43 53 63 43 66 55 84 26 93 21 101 15 79Z', shade)
    path(c, 'M23 -13L41 -14 49 -7 32 -7 39 9 29 15Z', light)
    path(c, 'M16 94L56 85 58 106 21 115Z', main, 3)
    path(c, 'M24 73L46 52 50 60 26 81Z', ink)
    path(c, 'M19 0L29 18 16 73 21 111', 'transparent', 3, ivory)
    path(c, 'M-2 -11Q14 -40 47 -27L61 -8 34 0 20 21Z', shade, 3)
    c.restore()
  }
  c.restore()
}

function sleeve(
  c: Pen,
  [shoulder, elbow, hand]: Limb,
  sign: number,
  palette: Palette,
  forearm: boolean,
  glove?: Glove,
) {
  const [shell, shade, light, , main = shell] = palette
  if (!forearm) {
    ellipse(c, elbow.x, elbow.y, 24, 24, shade)
    segment(c, shoulder, elbow, 77)
    c.scale(sign, 1)
    path(c, 'M-20 -12Q-6 -33 15 -23Q33 -15 31 12L28 32 33 61Q28 99 -23 89L-29 42 -22 22Z', main, 4)
    path(c, 'M-19 -9L-15 13 11 25 -15 24 -4 49 24 69 -2 63 -5 86 -21 81 -27 44 -20 21Z', shade)
    path(c, 'M-8 -22Q26 -28 23 25L12 3 7 0 12 18 -6 3Z', light)
    path(c, 'M5 -24Q15 -17 20 -3L27 58 19 53 13 1Q10 -14 1 -21Z', ink)
    path(c, 'M-3 -21Q5 -12 7 0L15 51 9 44 2 1 -11 -16Z', ink)
    c.restore()
    return
  }
  segment(c, elbow, hand, 72)
  c.scale(sign, 1)
  path(c, 'M-24 -7Q-4 -31 24 -13L31 2 27 19 30 34 20 60 -19 60 -25 37 -30 21Z', main, 4)
  path(c, 'M-23 -6L-11 -9 -18 4 7 13 -17 12 11 41 -14 30 -6 55 -18 54 -27 21Z', shade)
  path(c, 'M3 -11L16 -13 25 -2 17 20 16 4Z', light)
  path(c, 'M-20 48L20 51 18 70 -19 69Z', main, 3)
  path(c, 'M-20 54L19 57 18 63 -20 59Z', ink)
  c.restore()
  c.save()
  c.translate(hand.x, hand.y)
  c.rotate(Math.atan2(elbow.x - hand.x, hand.y - elbow.y))
  c.scale(sign, 1)
  drawHand(c, palette, glove)
  c.restore()
}

function drawHand(c: Pen, [main, , , accent]: Palette, glove?: Glove) {
  const { grip = 0, relax = 0, point = 0, heart = 0, roll = 1, join = 0, splay = 0 } = glove ?? {}
  const face = Math.sin(roll * Math.PI * 0.5)
  const edge = Math.cos(roll * Math.PI * 0.5)
  const width = 16 - 7 * edge + grip
  const tuck = grip - heart
  const thumb = 15 + 12 * splay - 11 * tuck - 8 * heart
  const thumbX = thumb * face - edge * (6 + 5 * tuck - 7 * join)
  const thumbY = 27 - 6 * splay + 3 * heart - 6 * tuck
  c.rotate((glove?.bend ?? 0) * face + 0.615 * join)
  c.scale(1, Math.cos(glove?.flex ?? 0))

  // Ink the outside of the glove once, then fill the padding across all four fingers.
  for (const border of [3.4, 0]) {
    c.fillStyle = c.strokeStyle = border ? ink : ivory
    c.beginPath()
    c.roundRect(-width - border / 2, -5, width * 2 + border, 30 + 5 * grip + border / 2, 10)
    c.fill()
    for (let i = 0; i < 4; i++) {
      const x = (10 - i * 6.6) * face
      const curl = i ? grip : grip - point - heart
      const reach = [39, 42, 39, 34][i] - relax * (3 + i)
      const pinch = i === 0 ? heart * 5 : 0
      const endX = x + ((4.8 - i * 3.5) * splay + pinch) * face - edge * (3 * relax + 6 * curl)
      c.beginPath()
      c.moveTo(x, 16)
      c.lineTo(endX, reach * (1 - curl) + 25 * curl - pinch)
      c.lineWidth = (i === 3 ? 10 : 12) + border
      c.stroke()
    }
    c.beginPath()
    c.moveTo(8 * face, 8)
    c.quadraticCurveTo((15 + 8 * heart) * face, 16, thumbX, thumbY)
    c.lineWidth = 12 + border
    c.stroke()
  }
  if (face < 0) {
    c.save()
    c.scale(-face, 1)
    path(c, 'M-11 7L-7 3H7L11 7V16L5 20H-5L-11 16Z', '#403764', 2)
    path(c, 'M-3 6H4L1 10H4L-3 17L-1 12H-5Z', accent)
    c.restore()
  } else {
    const radius = 4.5 * (1 - grip)
    ellipse(c, 0, 11, radius * face, radius, main)
    c.save()
    c.globalAlpha *= grip * face
    path(c, 'M-12 22Q-9 25 5 22L12 14', 'transparent', 2, '#c4b1cb')
    c.restore()
  }
  if (heart > 0) {
    c.translate(12 * face, 47)
    c.scale(heart, heart)
    path(c, 'M0 -8C-22 6 -6 13 0 6C6 13 22 6 0 -8Z', '#ff598e', 2)
  }
}

function helmet(c: Pen, pose: Pose, beat: number, [main, , , accent]: Palette) {
  c.save()
  c.translate(pose.head.x, pose.head.y)
  c.rotate(pose.tilt * 0.66 + Math.sin(beat * Math.PI) * 0.08)
  const yaw = pose.details?.face ?? 0
  const front = Math.cos(yaw)
  const turn = Math.sin(yaw)
  for (const side of [-1, 1]) {
    c.save()
    c.translate(12 * turn + side * (15 + 22 * Math.abs(front)), -36)
    c.scale(side, 1)
    path(c, 'M-22 9Q3 -24 16 -26Q22 -4 12 24Z', accent, 4)
    if (front > 0) path(c, 'M-9 1L13 -18 8 14Z', ink)
    c.restore()
  }
  ellipse(c, 0, 0, 60, 54, ink)
  ellipse(c, 0, 0, 57, 51, accent)
  const glass = c.createLinearGradient(0, -51, 0, 50)
  glass.addColorStop(0, '#191330')
  glass.addColorStop(0.31, '#4e4078')
  glass.addColorStop(0.35, '#130e23')
  glass.addColorStop(0.77, '#080817')
  glass.addColorStop(1, '#3f3059')
  c.save()
  c.beginPath()
  c.ellipse(0, 0, 55, 49, 0, 0, Math.PI * 2)
  c.clip()
  c.fillStyle = '#3d355b'
  c.fillRect(-56, -52, 112, 104)
  c.save()
  c.translate(-36 * turn, 0)
  path(c, 'M-51 -12Q0 -37 51 -12L45 23Q0 39 -45 23Z', ink, 3)
  path(c, 'M-28 -6L-1 13 28 -6 22 9 0 21 -24 9Z', main)
  path(c, 'M-19 -43L-8 -43 -9 -31 -20 -29ZM0 -44H11L13 -31 2 -32Z', accent)
  c.restore()
  if (front > -0.58) {
    c.translate(48 * turn, 0)
    const width = clamp(0.54 + 0.53 * front, 0.14, 1)
    c.scale(width, 1)
    ellipse(c, 0, 0, 56, 52, ink)
    ellipse(c, 0, 0, 54, 49, glass)
    path(c, 'M-41 -25Q-22 -54 17 -43Q-14 -41 -22 -26Z', '#877abd')
    path(c, 'M-27 -36Q-15 -43 2 -44L-13 -40 -20 -35Z', ivory)
    c.shadowColor = aqua
    c.shadowBlur = 13
    const blink = (beat + 32) % 8 > 7.8
    for (const side of [-1, 1]) {
      c.beginPath()
      c.roundRect(side * 21 - 5.5, blink ? 3 : -10, 11, blink ? 4 : 25, 6)
      c.fillStyle = aqua
      c.fill()
    }
    path(c, 'M-10 20Q-8 27 0 21Q7 27 10 20', 'transparent', 3.5, aqua)
  }
  c.restore()
  for (const side of [-1, 1]) {
    if (side * turn > 0.36) continue
    c.save()
    c.translate(side * 55 * Math.abs(front), 0)
    c.scale(side * (1 + Math.abs(turn) * 0.68), 1)
    ellipse(c, 0, 2, 15, 27, ink)
    ellipse(c, 1, 0, 11, 24, '#b8b5ce')
    ellipse(c, 4, 0, 9, 22, accent)
    ellipse(c, 7, 0, 6, 18, main)
    path(c, 'M2 -17L8 -15 10 -6 5 -9Z', ivory)
    c.restore()
  }
  c.restore()
}

export function coach(c: Pen, pose: Pose, beat: number, skin: number) {
  const palette = outfit(skin)
  const { details } = pose
  const front = Math.cos(details?.chest ?? 0)
  const near = (a: Limb) => ((a[0].z ?? 0) + (a[1].z ?? 0)) * 0.5
  const sides = [
    { arm: pose.leftArm, leg: pose.leftLeg, sign: -1, ...details?.left },
    { arm: pose.rightArm, leg: pose.rightLeg, sign: 1, ...details?.right },
  ]
  c.save()
  c.lineCap = 'round'
  c.lineJoin = 'round'
  for (const { shoe } of sides) {
    if (!shoe) continue
    const p = shoe.contact
    c.save()
    c.globalAlpha = clamp(1 + p.y / 120)
    ellipse(c, p.x - 13 * Math.sin(shoe.yaw), 33, 48, 9, '#180b3c88')
    c.restore()
  }
  for (const { leg, sign, shoe } of sides.sort((a, b) => near(a.leg) - near(b.leg))) {
    pants(c, leg, sign * Math.sign(Math.cos(details?.hips ?? 0)), palette, shoe)
  }
  sides.sort((a, b) => near(a.arm) - near(b.arm))
  for (const { arm, sign, glove } of sides) {
    if (near(arm) < -12 || front < -0.65) {
      sleeve(c, arm, sign, palette, false)
      sleeve(c, arm, sign, palette, true, glove)
    }
  }
  jacket(c, pose, palette)
  for (const { arm, sign } of sides) {
    if (near(arm) >= -12 && front >= -0.65) sleeve(c, arm, sign, palette, false)
  }
  helmet(c, pose, beat, palette)
  for (const { arm, sign, glove } of sides) {
    if (near(arm) >= -12 && front >= -0.65) sleeve(c, arm, sign, palette, true, glove)
  }
  c.restore()
}

export function demoPair(c: Pen, first: Pose, second: Pose, beat: number) {
  c.clearRect(0, 0, 640, 400)
  for (const [i, pose] of [first, second].entries()) {
    c.save()
    c.translate(i ? 480 : 160, 314)
    c.scale(0.5, 0.5)
    ellipse(c, 0, 30, 160, 22, '#16112e88')
    coach(c, pose, beat, i ? 1 : 2)
    c.restore()
  }
}

export function pictogram(c: Pen, pose: Pose, active: boolean, colors?: string[]) {
  const body = active ? ink : ivory
  const marker = active ? '#fa4739' : aqua
  c.save()
  c.scale(c.canvas.width / 640, c.canvas.height / 640)
  c.translate(320, 555)
  c.lineCap = 'round'
  c.lineJoin = 'round'
  const limbs = [pose.leftArm, pose.rightArm, pose.leftLeg, pose.rightLeg]
  for (const [i, [a, b, d]] of limbs.entries()) {
    if (!visible(limbs[i])) continue
    c.beginPath()
    c.moveTo(a.x, a.y)
    c.lineTo(b.x, b.y)
    c.lineTo(d.x, d.y)
    c.strokeStyle = colors?.[i] ?? body
    c.lineWidth = 38
    c.stroke()
  }
  const neck = mid(pose.leftArm[0], pose.rightArm[0])
  const hip = mid(pose.leftLeg[0], pose.rightLeg[0])
  if (visibleTorso(pose)) {
    segment(c, neck, hip, 130)
    path(c, 'M-47 -18L48 -18 39 148 -39 148Z', colors?.[4] ?? body)
    c.restore()
  }
  ellipse(c, pose.head.x, pose.head.y - 8, 45, 45, body)
  if (pose.details) {
    const { left, right, face } = pose.details
    if (Math.abs(Math.sin(face)) > 0.45)
      ellipse(c, pose.head.x + Math.sin(face) * 32, pose.head.y - 10, 10, 10, marker)
    if (Math.abs(face) > 1) {
      c.save()
      c.scale(Math.sign(face), 1)
      const spin = Math.abs(face) > Math.PI
      const arrow = spin ? 'M104 -218 C-183 -270 -268 -98 118 -153' : 'M102 -192H223'
      path(c, arrow, 'transparent', 22, marker)
      path(
        c,
        spin ? 'M69 -187L124 -154 83 -109' : 'M181 -232L226 -192 181 -152',
        'transparent',
        22,
        marker,
      )
      c.restore()
    } else if (Math.max(left.shoe.contact.y, right.shoe.contact.y) < -10) {
      for (const s of [-1, 1]) {
        c.save()
        c.scale(s, 1)
        path(c, 'M192 -65V-180M148 -132L192 -180 236 -132', 'transparent', 21, marker)
        c.restore()
      }
    }
    for (const [index, shoe] of [left.shoe, right.shoe].entries()) {
      const endpoint = limbs[index + 2][2]
      c.beginPath()
      c.moveTo(endpoint.x, endpoint.y)
      c.lineTo(endpoint.x + 48 * Math.sin(shoe.yaw), endpoint.y + 35 * Math.sin(shoe.pitch) + 6)
      c.strokeStyle = colors?.[index + 2] ?? body
      c.lineWidth = 23
      c.stroke()
    }
  }
  for (const [, , d] of limbs.filter(visible)) {
    ellipse(c, d.x, d.y, 21, 21, colors ? ivory : marker)
  }
  c.restore()
}
