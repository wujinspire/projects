import { Part } from './cel'
import type { Ring } from './cel'
import type { Palette } from './coach'

const ink = '#18142f'
const dark = '#27203f'
const denim = '#403764'
const stitch = '#716194'
const cream = '#fff9ea'
const mint = '#5bfff3'
const sides = [-1, 1]

function bolt(part: Part, color: string, y: number, z: number, scale: number, depth = 2.2) {
  part.patch(
    color,
    [0, y, z],
    [
      [-6, 12],
      [8, 12],
      [0, 2],
      [7, 2],
      [-6, -14],
      [-2, -3],
      [-10, -3],
    ].map(([x, y]) => [x * scale, y * scale]),
    depth,
    0,
    [0, z < 0 ? Math.PI : 0, 0],
  )
}

export function helmet([main, shade, light, accent]: Palette) {
  const p = new Part()
  p.oval(dark, [0, 0, -2], [60, 53, 52], 3.4)
  p.oval(accent, [0, 0, 4], [59, 51, 51], 1.5)
  p.oval(ink, [0, 0, 9], [56, 48, 49], -2)
  p.oval(stitch, [0, 0, -26], [49, 42, 29], 1.8)
  p.oval(ink, [0, 0, -41], [39, 30, 17], 1.8)
  bolt(p, accent, 0, -53, 1.25, 5)
  for (const s of sides) {
    p.patch(
      accent,
      [0, 0, -9],
      [
        [s * 17, 36],
        [s * 45, 61],
        [s * 48, 45],
        [s * 45, 18],
      ],
      18,
      3,
    )
    p.patch(
      shade,
      [0, 0, 13],
      [
        [s * 25, 35],
        [s * 43, 56],
        [s * 43, 23],
      ],
      1,
      0.8,
    )
    p.patch(
      light,
      [0, 0, 15],
      [
        [s * 34, 43],
        [s * 42, 53],
        [s * 42, 40],
      ],
      1,
    )
    p.oval(ink, [s * 54, 1, 0], [18, 30, 25], 2.6)
    p.oval('#ddd8fa', [s * 60, 1, 0], [14, 27, 22], 1)
    p.oval(accent, [s * 64, 1, 0], [13, 24, 20], 1.4)
    p.oval(main, [s * 68, 1, 0], [11, 20, 17], 0.7)
    p.oval(light, [s * 71, 13, 6], [4.5, 4.2, 5], -1)
    p.panel(ink, [s * 78, 1, 0], [3, 16, 4], [s * 0.36, 0, 0])
    p.panel(mint, [s * 79, 1, 0], [2, 11, 2], [s * 0.36, 0, 0], -1)
  }
  return p
}

export function torso([main, shade, light, accent]: Palette) {
  const p = new Part()
  p.loft(
    ink,
    [
      [9, 40, 25],
      [47, 43, 30],
      [92, 48, 34],
      [122, 53, 34],
      [139, 36, 26],
      [155, 21, 19],
    ],
    2,
  )
  p.loft(
    dark,
    [
      [49, 43, 31],
      [66, 45, 33],
      [83, 47, 34],
    ],
    0,
    -0.48,
    0.48,
  )
  bolt(p, cream, 79, 32.7, 1.06)
  p.seam(
    '#ffcc41',
    [
      [-17, 127, 28],
      [-11, 107, 34],
      [1, 100, 35],
      [13, 109, 34],
      [18, 126, 28],
    ],
    1.3,
  )
  const coat: Ring[] = [
    [20, 52, 34],
    [29, 57, 38],
    [37, 56, 36],
    [47, 61, 40],
    [61, 56, 38],
    [82, 56, 38],
    [112, 62, 40],
    [130, 64, 38],
    [142, 55, 32],
    [150, 29, 24],
  ]
  p.loft(main, coat, 2.6, 0.35, Math.PI * 2 - 0.35)
  p.loft(
    shade,
    [
      [18, 51, 35],
      [22, 56, 38],
      [33, 57, 39],
    ],
    1.8,
    0.34,
    Math.PI * 2 - 0.34,
  )
  p.oval(shade, [0, 133, -28], [53, 27, 24], 2.8)
  p.oval(accent, [0, 130, -33], [48, 20, 21], 1.2)
  p.panel(ink, [0, 80, -39], [49, 44, 6], [0, 0, -0.085], 1.2, 7)
  bolt(p, light, 81, -41.5, 1.27)
  for (const s of sides) {
    const edge = 0.36 * s
    const trim = coat.map(
      ([y, x, z]) => [x * Math.sin(edge), y, z! * Math.cos(edge)] as [number, number, number],
    )
    p.seam(ink, trim, 3.7, 0.5)
    p.seam(
      cream,
      trim.map(([x, y, z]) => [x + 1.7 * s, y, z + 2]),
      1.5,
    )
    p.panel(ink, [s * 38, 57, 29], [23, 5, 4], [0, 0.59 * s, s * 0.58], 1)
    p.panel(light, [s * 45, 58, 25], [4, 13, 4], [0, 0.62 * s, s * 0.11])
    p.panel(shade, [s * 30, 132, 20], [48, 20, 29], [0, 0.22 * s, s * 0.51], 2.2, 6)
    p.panel(light, [s * 27, 128, 35], [23, 4, 3], [0, 0.22 * s, s * 0.51])
    p.seam(
      cream,
      [
        [s * 28, 128, 36],
        [s * 32, 116, 37],
        [s * 30, 101, 38],
      ],
      1.7,
      0.8,
    )
    p.panel(ink, [s * 30, 100, 38], [4.2, 9, 4], undefined, 0.4)
    p.panel(s < 0 ? accent : mint, [s * 41, 100, 31], [15, 8, 4], [0, s * 0.65, s * 0.21], 1.2)
    p.panel(ink, [s * 41, 100, 34], [8, 2, 2], [0, s * 0.65, s * 0.21])
  }
  return p
}

export function belt([, , , accent]: Palette) {
  const p = new Part()
  p.loft(
    dark,
    [
      [-21, 43, 26],
      [-8, 52, 34],
      [20, 50, 33],
      [33, 43, 28],
    ],
    2,
  )
  p.loft(
    ink,
    [
      [5, 53, 36],
      [19, 52, 35],
    ],
    1.5,
  )
  p.panel('#d5cde5', [0, 12, 36], [25, 15, 4], undefined, 1)
  p.panel(ink, [0, 12, 39], [16, 8, 2])
  for (const s of sides) p.panel(denim, [s * 28, 12, 30], [7, 19, 4], [0, s * 0.49, 0], 0.8)
  p.panel(ink, [-34, -12, 35], [11, 47, 4], [0, -0.4, 0.09], 1)
  p.panel(accent, [-34, -22, 38], [10, 6, 4], [0, -0.4, 0.09])
  return p
}

export function sleeve([main, shade, light, accent]: Palette, s: number) {
  const upper = new Part()
  const rings: Ring[] = [
    [-86, 19],
    [-77, 26],
    [-67, 27],
    [-58, 30],
    [-47, 27],
    [-29, 29],
    [-9, 31],
    [4, 29],
    [14, 24],
    [21, 17],
    [25, 8],
    [26, 1],
  ]
  upper.loft(main, rings, 2.4)
  const trim: Ring[] = rings.map(([y, r]) => [y, r + 0.8])
  for (const phi of [0.84, 1.22]) {
    const at = s * phi
    upper.loft(ink, trim.slice(2), 0, at - 0.12, at + 0.12)
  }
  upper.panel(light, [s * 9, -15, 29], [10, 5, 2], [0, s * 0.32, s * 0.21])
  const lower = new Part()
  lower.loft(
    main,
    [
      [-60, 17],
      [-49, 23],
      [-30, 27],
      [-25, 25],
      [-12, 28],
      [1, 26],
      [13, 22],
      [20, 13],
      [22, 3],
    ],
    2.2,
  )
  lower.loft(
    shade,
    [
      [-69, 17],
      [-60, 19],
      [-53, 19],
      [-50, 23],
    ],
    1.6,
  )
  lower.loft(ink, [
    [-62, 19],
    [-58, 20],
  ])
  lower.loft(accent, [
    [-68, 17.5],
    [-65, 18.5],
  ])
  lower.loft(
    light,
    [
      [-45, 24],
      [-33, 27.6],
    ],
    0,
    s * 0.91 - 0.13,
    s * 0.91 + 0.13,
  )
  return { upper, lower }
}

export function hand([main, , , accent]: Palette, s: number) {
  const palm = new Part()
  palm.oval(cream, [0, -9, 0], [14.5, 16, 8.5], 1.7)
  palm.oval(main, [0, -10, 8], [5, 5, 1.5])
  palm.oval(denim, [0, -10, -6], [13, 11, 4.4], 0.7)
  palm.panel(accent, [0, -9, -10], [14, 4, 1])
  const thumb = new Part()
  thumb.position.set(-9 * s, -6, 0)
  thumb.oval(cream, [0, -8, 0], [5.3, 13, 5.3], 1.25)
  const index = new Part()
  index.position.set(-9 * s, -18, 0)
  index.oval(cream, [0, -10, 0], [4.6, 15, 5], 1.25)
  index.oval(main, [0, -20, -3], [3.6, 4, 1.8])
  const fingers = new Part()
  fingers.position.set(0, -18, 0)
  for (const [i, x] of [-2, 5, 11].entries()) {
    fingers.oval(cream, [s * x, -10 + i * 1.7, 0], [4.5, 16 - i * 2.3, 5], 1.1, [
      0,
      0,
      s * (i - 0.3) * 0.155,
    ])
  }
  const heart = new Part()
  heart.position.set(0, -47, 0)
  heart.patch(
    '#ff497c',
    [0, 0, -1],
    [
      [0, -7],
      [-9, 1],
      [-7, 7],
      [-3, 8],
      [0, 5],
      [3, 8],
      [7, 7],
      [9, 1],
    ],
    3,
    1,
  )
  palm.add(index, thumb, fingers, heart)
  return { palm, index, thumb, fingers, heart }
}

export function pants([main, , , accent]: Palette, s: number) {
  const thigh = new Part()
  thigh.loft(
    denim,
    [
      [-126, 13],
      [-116, 26],
      [-106, 31],
      [-92, 34],
      [-82, 32],
      [-69, 34],
      [-40, 36],
      [-22, 37],
      [-4, 35],
      [12, 29],
      [18, 9],
    ],
    2.3,
  )
  const side = 1.1 * s
  thigh.loft(
    dark,
    [
      [-88, 34.5],
      [-68, 35],
      [-27, 38],
      [-16, 37],
    ],
    0,
    side - 0.18,
    side + 0.18,
  )
  thigh.panel(dark, [s * 30, -48, 20], [33, 44, 11], [0, s * 0.96, s * 0.07], 1.9, 4)
  thigh.panel(stitch, [s * 35, -33, 23], [36, 14, 7], [0, s * 0.96, s * 0.07], 1.6, 2)
  thigh.panel(main, [s * 35, -54, 23], [6, 20, 4], [0, s * 0.96, s * 0.07])
  thigh.panel(accent, [s * 31, -13, 21], [11, 6, 4], [0, s * 0.96, 0])
  const shin = new Part()
  shin.loft(
    denim,
    [
      [-103, 18],
      [-89, 21],
      [-83, 28],
      [-75, 26],
      [-64, 31],
      [-39, 32],
      [-27, 30],
      [-11, 34],
      [0, 32],
      [13, 26],
      [19, 13],
    ],
    2.3,
  )
  shin.loft(
    ink,
    [
      [-111, 17],
      [-96, 20],
      [-91, 22],
      [-86, 22],
    ],
    1.8,
  )
  shin.loft(main, [
    [-106, 18.5],
    [-100, 20],
  ])
  shin.loft(
    stitch,
    [
      [-71, 29],
      [-52, 33],
      [-30, 32],
    ],
    0,
    s * 0.96 - 0.15,
    s * 0.96 + 0.15,
  )
  return { thigh, shin }
}

export function sneaker([main, , , accent]: Palette) {
  const p = new Part()
  p.loft(
    ink,
    [
      [-27, 16, 25, 8],
      [-25, 22, 31, 9],
      [-20, 23, 34, 11],
    ],
    1.7,
  )
  p.loft(
    cream,
    [
      [-23, 23, 32, 10],
      [-19, 24, 35, 11],
      [-13, 24, 35, 11],
    ],
    1.4,
  )
  p.loft(
    cream,
    [
      [-13, 23, 35, 11],
      [-6, 22, 34, 11],
      [0, 21, 26, 6],
      [9, 20, 20, 0],
      [13, 19, 19, 0],
    ],
    2,
  )
  p.loft(
    accent,
    [
      [6, 20, 22],
      [11, 21, 21],
      [15, 19, 19],
    ],
    1,
  )
  p.panel(denim, [0, 3, 23], [25, 28, 6], [-0.81, 0, 0], 1.3)
  for (let i = 0; i < 3; i++)
    p.panel(cream, [0, 10 - 5 * i, 21 + 5 * i], [25, 2.8, 3], [-0.78, 0, 0], 0.5)
  for (const s of sides) {
    p.panel(accent, [s * 21, -5, 9], [20, 6, 4], [0, s * 1.5, -s * 0.41])
    p.panel(main, [s * 21, -18, 1], [14, 3, 4], [0, s * 1.35, 0])
  }
  p.panel(main, [0, 0, -20], [16, 8, 6])
  return p
}
