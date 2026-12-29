import { chinese } from './i18n'
import type { motion } from './motion'

export type Footwork =
  | 'plant'
  | 'tap'
  | 'lunge'
  | 'heel'
  | 'knee'
  | 'kick'
  | 'back'
  | 'hook'
  | 'turn'
  | 'spin'
  | 'skip'
  | 'jump'
  | 'cross'
  | 'flick'
  | 'mambo'
  | 'arabesque'
export type Hand = 'palm' | 'back' | 'point' | 'fist' | 'heart' | 'clap'
export type Groove = Exclude<keyof typeof motion, 'pivot'>

// Angles start at the hip and increase outwards. The first pair leads on the named side.
type Move = readonly [
  name: string,
  arms: [number, number, number, number],
  weight: number,
  lean: number,
  sink: number,
  foot: Footwork,
  hand: Hand,
  tip: string,
]

export const moves = {
  rest: ['准备', [14, 7, 14, 7], 0, 0, 6, 'plant', 'back', '放松双肩，膝盖微屈'],
  raise: ['举手开场', [156, 174, 156, 174], 0, 0, 0, 'plant', 'palm', '双手向上，掌心朝前'],
  open: ['双臂平展', [90, 90, 90, 90], 0, 0, 12, 'plant', 'palm', '四指并拢，掌心朝前'],
  star: ['双臂高举', [135, 142, 135, 142], 0, 0, 0, 'plant', 'back', '手背向前，手臂打开'],
  up: ['向上推', [128, 174, 128, 174], 0, 0, 3, 'plant', 'palm', '小臂向上，亮出掌心'],
  flex: ['屈肘亮相', [92, 170, 92, 170], 0, 0, 18, 'plant', 'fist', '握拳，双肘与肩齐平'],
  down: ['下沉外推', [54, 55, 54, 55], 0, 0, 38, 'plant', 'palm', '屈膝，掌心推向两边'],
  low: ['半蹲收拳', [74, 196, 74, 196], 0, 0, 43, 'plant', 'fist', '重心下沉，拳收肩前'],
  wing: ['展翅下压', [86, 8, 86, 8], 0, 0, 20, 'plant', 'back', '抬肘，手背朝前'],
  cross: ['胸前交叉', [-14, -139, -14, -120], 0, 0, 14, 'plant', 'back', '双腕交叉，手背朝前'],
  clap: ['胸前合掌', [22, -120, 22, -120], 0, 0, 21, 'plant', 'clap', '掌心相对，合拍时并拢'],
  crown: ['头顶抱圆', [144, 216, 144, 216], 0, 0, 0, 'plant', 'heart', '指尖相对，双肘撑开'],
  jump: ['开合跳', [115, 118, 115, 118], 0, 0, 0, 'jump', 'palm', '微蹲起跳，落地屈膝'],
  pop: ['双肩弹起', [38, 162, 38, 162], 0, 0, 10, 'plant', 'heart', '抬肩，双手在脸侧比心'],
  fan: ['翻掌开花', [-9, 161, -9, 161], 0, 0, 9, 'plant', 'palm', '脸侧翻掌，手指张开'],
  reach: ['侧伸', [93, 95, 42, -53], 43, 12, 25, 'lunge', 'palm', '迈开一步，伸直的手掌心朝前'],
  disco: ['斜上指', [140, 145, 48, -47], -25, -9, 12, 'tap', 'point', '同侧手指天，脚尖点地'],
  wave: ['举手摆胯', [98, 173, 43, -45], 36, 11, 19, 'lunge', 'back', '提腕，髋部向外送'],
  pull: ['拉弓', [90, 96, 72, 216], 31, 5, 23, 'lunge', 'fist', '横向迈步，另一肘向后拉'],
  sweep: ['斜下扫', [66, 59, 126, 125], 29, 16, 20, 'lunge', 'back', '屈膝下沉，手背向外'],
  push: ['双手侧推', [94, 99, -44, -122], 46, 10, 27, 'lunge', 'palm', '弓步，双手同向推'],
  sky: ['向上冲拳', [160, 175, 23, 15], -19, -13, 7, 'heel', 'fist', '握拳冲高，同侧勾脚尖'],
  knee: ['抬膝', [91, 87, 38, 49], -49, 9, 7, 'knee', 'palm', '大腿抬高，脚尖向下'],
  kick: ['侧踢', [85, 85, 126, 140], -55, -13, 6, 'kick', 'back', '先提膝再伸腿，绷脚尖'],
  step: ['侧点步', [35, 40, 58, 196], -32, -9, 14, 'tap', 'palm', '重心留在支撑腿，点脚尖'],
  curl: ['提膝收肘', [66, 178, 74, 64], -47, 10, 10, 'knee', 'fist', '同侧膝盖向肘靠近'],
  heel: ['脚跟点地', [18, -65, 128, 164], -32, 6, 13, 'heel', 'back', '勾脚尖，反侧手上举'],
  hook: ['后勾腿', [149, 177, 76, -22], -51, -4, 6, 'hook', 'point', '脚跟向后勾，同侧指天'],
  turn: ['转侧推', [65, 117, 83, 94], 19, 3, 27, 'turn', 'palm', '脚尖跟着转，面向侧边推掌'],
  spin: ['转一圈', [149, 211, 63, 18], 20, -7, 9, 'spin', 'back', '收臂转一圈，面向屏幕定格'],
  rope: ['跳绳步', [33, 78, 33, 78], -20, 5, 7, 'skip', 'fist', '手腕画圈，换脚轻跳'],
  frame: ['脸侧定格', [117, 214, 47, 195], -22, -13, 13, 'cross', 'heart', '脚尖交叉，双手框住脸'],
  flick: ['踢弹步', [52, -61, 99, 153], -51, 8, 16, 'flick', 'point', '小腿前弹，对侧手提腕'],
  back: ['后撤步', [119, 148, 112, 5], -19, -8, 28, 'back', 'palm', '脚尖向后点，手掌向上翻'],
  mambo: ['前踏步', [30, 145, 71, -20], 23, 12, 32, 'mambo', 'fist', '脚掌向前踩，双肘反向摆'],
  line: ['燕式平衡', [109, 117, 46, 19], -49, -20, 8, 'arabesque', 'back', '后腿抬起，身体向前倾'],
  lock: ['锁肩', [103, 19, 36, 138], 29, 18, 34, 'lunge', 'fist', '一侧抬肘，沉肩定住'],
  vogue: ['折腕步', [144, 215, 79, 198], -27, 7, 5, 'cross', 'palm', '手腕内折，脚尖交叉'],
  twist: ['扭胯', [69, 185, 99, 14], 24, -13, 26, 'mambo', 'back', '脚掌带动髋部，反向送肩'],
  bloom: ['托花步', [68, -57, 140, 225], -38, 15, 3, 'tap', 'heart', '指尖靠拢，另一手弯过头顶'],
  stride: ['弓步下刺', [49, 5, 148, 124], 48, 22, 39, 'lunge', 'point', '一手指地，另一手指天'],
  snap: ['弹指提膝', [133, 113, 84, 224], -49, -6, 5, 'knee', 'heart', '甩腕比心，膝盖向外打开'],
  skim: ['交叉扫腿', [57, 66, 117, 187], -37, -8, 19, 'cross', 'back', '脚尖掠过前方，双臂斜开'],
} as const satisfies Record<string, Move>

const english: Record<keyof typeof moves, [name: string, tip: string]> = {
  rest: ['Get ready', 'Relax your shoulders. Soften your knees.'],
  raise: ['Hands up', 'Reach up, palms forward.'],
  open: ['Arms wide', 'Fingers together, palms forward.'],
  star: ['High V', 'Spread your arms, palms back.'],
  up: ['Push up', 'Lift your forearms, palms out.'],
  flex: ['Flex', 'Make fists. Elbows at shoulder height.'],
  down: ['Low push', 'Bend your knees and push out.'],
  low: ['Squat', 'Sink low, fists by your shoulders.'],
  wing: ['Wings', 'Elbows up, palms back.'],
  cross: ['Wrist cross', 'Cross at your chest, palms in.'],
  clap: ['Clap', 'Clap on the beat at chest height.'],
  crown: ['Crown', 'Fingertips meet overhead, elbows wide.'],
  jump: ['Star jump', 'Dip, jump and land softly.'],
  pop: ['Shoulder pop', 'Shrug and make hearts by your cheeks.'],
  fan: ['Fan out', 'Turn palms out and spread your fingers.'],
  reach: ['Reach', 'Step wide and reach, palm forward.'],
  disco: ['Disco point', 'Point up and tap the same foot.'],
  wave: ['Hip sway', 'Lift your wrist and swing your hip out.'],
  pull: ['Bow pull', 'Step out. Pull the other elbow back.'],
  sweep: ['Sweep', 'Bend low, backs of hands out.'],
  push: ['Side push', 'Lunge and push both palms sideways.'],
  sky: ['High punch', 'Punch up and flex the same foot.'],
  knee: ['Knee lift', 'Thigh up, toes down.'],
  kick: ['Side kick', 'Lift your knee, kick and point your toes.'],
  step: ['Toe tap', 'Tap lightly. Keep your weight back.'],
  curl: ['Knee crunch', 'Bring knee and elbow together.'],
  heel: ['Heel tap', 'Toes up, opposite hand high.'],
  hook: ['Heel curl', 'Heel back, same hand points up.'],
  turn: ['Turn & push', 'Pivot your feet and push to the side.'],
  spin: ['Spin', 'Arms in. Turn once and face front.'],
  rope: ['Skip', 'Circle your wrists and switch feet.'],
  frame: ['Face frame', 'Cross your toes and frame your face.'],
  flick: ['Kick flick', 'Flick one foot. Lift the opposite wrist.'],
  back: ['Step back', 'Tap behind and turn palms up.'],
  mambo: ['Mambo', 'Rock forward and pump your elbows.'],
  line: ['Balance', 'Lift one leg behind and lean forward.'],
  lock: ['Lock', 'Lift one elbow. Drop and freeze.'],
  vogue: ['Wrist fold', 'Fold wrists in and cross your toes.'],
  twist: ['Hip twist', 'Pivot your feet. Counter with shoulders.'],
  bloom: ['Bloom', 'Fingertips in, other arm arched high.'],
  stride: ['Lunge', 'Point one hand down and one up.'],
  snap: ['Knee pop', 'Flick a heart, knee turned out.'],
  skim: ['Leg sweep', 'Sweep toes across. Arms diagonal.'],
}

export type Step = keyof typeof moves | `L${keyof typeof moves}` | `R${keyof typeof moves}`

export function move(step: Step) {
  const sided = step.startsWith('L') || step.startsWith('R')
  const key = (sided ? step.slice(1) : step) as keyof typeof moves
  if (!Object.hasOwn(moves, key)) throw new Error('Unknown move ' + step)
  const [title, arms, weight, lean, sink, foot, hand, hint] = moves[key]
  const label = chinese ? title : english[key][0]
  const tip = chinese ? hint : english[key][1]
  const side = step.startsWith('R') ? 1 : -1
  const name = !sided
    ? label
    : chinese
      ? (side < 0 ? '左' : '右') + label
      : label + (side < 0 ? ' left' : ' right')
  return { key, name, tip, arms, weight: weight * side, lean: lean * side, sink, foot, hand, side }
}

export type MoveSpec = ReturnType<typeof move>
