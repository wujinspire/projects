import type { Limb, Point, Pose } from './dance'
import { mid } from './dance'
import { visible, visibleTorso } from './score'

type Pen = CanvasRenderingContext2D
type Palette = [string, string, string, string]
const ink = '#16112e'
const ivory = '#fff9e9'
const aqua = '#55fff8'
const palettes: Palette[] = [
  ['#ffcc16', '#f67b02', '#fff58b', '#f44a2e'],
  ['#46f6dc', '#0997b8', '#dafffc', '#ff5093'],
  ['#ff618a', '#bc206b', '#ffd7bc', '#a17fff'],
  ['#ba91ff', '#6135d6', '#f9deff', '#00cbbd'],
  ['#bdfb4a', '#609f0d', '#f4ffab', '#ff7822'],
]

const shapes = new Map<string, Path2D>()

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

function pants(c: Pen, [hip, knee, foot]: Limb, side: number, [main, , , accent]: Palette) {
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
  c.scale(side, 1)
  c.rotate(foot.y * 0.004)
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
  path(c, 'M-46 72L46 69 56 147Q13 160 -53 146Z', '#2e254e', 4)
  path(c, 'M-52 110L50 114 49 133 -51 128Z', ink, 3)
  path(c, 'M-13 115L13 116 12 130 -15 129Z', '#a399bb')
  path(c, 'M-9 118L8 119 7 127 -10 126Z', ink)
  path(c, 'M-39 125L-23 125 -18 168 -30 187Z', ink, 3)
  path(c, 'M-35 146L-24 145 -22 153 -33 155Z', accent)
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
  [main, shade, light]: Palette,
  forearm: boolean,
) {
  if (!forearm) {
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
  c.translate(0, 72)
  path(
    c,
    'M-13 -5Q-16 1 -15 7L-24 19Q-25 26 -20 26L-12 22 -11 36Q-10 43 -5 40L-3 43Q1 45 4 39Q10 42 12 35L16 28Q21 11 13 -4Z',
    ivory,
    3.5,
  )
  path(c, 'M-13 -1L-10 9 -18 20 -9 15 -5 37 0 17 14 6 12 -4Z', '#b5afcd')
  path(c, 'M-4 27L-3 40M4 24L5 38M11 22L11 33', 'transparent', 1.8)
  c.restore()
}

function helmet(c: Pen, pose: Pose, beat: number, [main, , , accent]: Palette) {
  c.save()
  c.translate(pose.head.x, pose.head.y)
  c.rotate(pose.tilt * 0.66 + Math.sin(beat * Math.PI) * 0.08)
  for (const side of [-1, 1]) {
    c.save()
    c.scale(side, 1)
    path(c, 'M17 -38Q42 -64 54 -62Q60 -48 50 -9Z', accent, 4)
    path(c, 'M27 -39L51 -57 46 -22Z', ink)
    path(c, 'M36 -39L48 -50 44 -34Z', '#55446f')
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
  ellipse(c, 0, 0, 54, 49, glass)
  path(c, 'M-41 -25Q-22 -54 17 -43Q-14 -41 -22 -26Z', '#877abd')
  path(c, 'M-27 -36Q-15 -43 2 -44L-13 -40 -20 -35Z', ivory)
  for (const side of [-1, 1]) {
    c.save()
    c.scale(side, 1)
    ellipse(c, 54, 2, 15, 27, ink)
    ellipse(c, 56, 0, 11, 24, '#b8b5ce')
    ellipse(c, 59, 0, 9, 22, accent)
    ellipse(c, 62, 0, 6, 18, main)
    path(c, 'M57 -17L63 -15 65 -6 60 -9Z', ivory)
    c.shadowColor = aqua
    c.shadowBlur = 13
    c.beginPath()
    const blink = (beat + 32) % 8 > 7.8
    c.roundRect(15, blink ? 3 : -10, 11, blink ? 4 : 25, 6)
    c.fillStyle = aqua
    c.fill()
    c.restore()
  }
  path(c, 'M-10 20Q-8 27 0 21Q7 27 10 20', 'transparent', 3.5, aqua)
  c.restore()
}

export function coach(c: Pen, pose: Pose, beat: number, skin: number) {
  const palette = palettes[(skin - 1) % palettes.length]
  c.save()
  c.lineCap = 'round'
  c.lineJoin = 'round'
  pants(c, pose.leftLeg, -1, palette)
  pants(c, pose.rightLeg, 1, palette)
  jacket(c, pose, palette)
  sleeve(c, pose.leftArm, -1, palette, false)
  sleeve(c, pose.rightArm, 1, palette, false)
  helmet(c, pose, beat, palette)
  sleeve(c, pose.leftArm, -1, palette, true)
  sleeve(c, pose.rightArm, 1, palette, true)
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
  for (const [, , d] of limbs.filter(visible)) {
    ellipse(c, d.x, d.y, 21, 21, colors ? ivory : marker)
  }
  c.restore()
}
