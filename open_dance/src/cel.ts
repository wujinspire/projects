import {
  BackSide,
  BufferAttribute,
  BufferGeometry,
  CapsuleGeometry,
  CatmullRomCurve3,
  Euler,
  ExtrudeGeometry,
  Group,
  Matrix4,
  Mesh,
  ShaderMaterial,
  Shape,
  SphereGeometry,
  TubeGeometry,
  Vector3,
} from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'

export type Vec = [number, number, number]
export type Ring = [y: number, xRadius: number, zRadius?: number, z?: number]
type Offset = [x: number, y: number]

const origin: Vec = [0, 0, 0]
const tau = 2 * Math.PI

const vertexShader = `
  attribute vec4 paint;
  varying vec4 tint;
  varying vec3 n;
  varying vec3 local;

  void main() {
    local = position;
    n = normalize(normalMatrix * normal);
    tint = paint;
    vec4 p = modelViewMatrix * vec4(position, 1.0);
    #ifdef OUTLINE
      p.xyz += n * max(paint.w, 0.0);
      p.z -= 0.55;
    #endif
    gl_Position = projectionMatrix * p;
  }
`

const fragmentShader = `
  uniform float blink;
  varying vec4 tint;
  varying vec3 n;
  varying vec3 local;

  vec3 visor(vec3 normal) {
    vec2 p = local.xy;
    float edge = 1.0 - normal.z;
    vec3 glass = mix(vec3(0.05,0.035,0.105), vec3(0.27,0.18,0.42), edge * edge);
    float shine = normal.y - 0.14 * normal.x;
    glass += smoothstep(0.35,0.39,shine) * vec3(0.14,0.12,0.25);
    glass += smoothstep(0.67,0.7,shine) * vec3(0.14,0.13,0.23);
    float streak = length((normal.xy - vec2(-0.44,0.64)) * vec2(0.5,1.2));
    glass += (1.0 - smoothstep(0.058,0.08,streak)) * vec3(0.52,0.55,0.55);
    vec2 eyes = vec2(abs(p.x) - 20.5, p.y - 1.5);
    eyes.y = max(abs(eyes.y) - 7.8 * blink, 0.0);
    float eye = length(eyes) - (2.1 + 3.2 * blink);
    vec2 smile = vec2(abs(p.x) - 5.4, p.y + 15.0);
    float mouth = max(abs(length(smile) - 5.8) - 1.65, smile.y + 1.1);
    float d = min(eye, mouth);
    vec3 led = vec3(0.28,1.0,0.965);
    return mix(glass + led * 0.39 * exp(-max(0.0,d) * 0.23), led, 1.0-smoothstep(-0.65,0.65,d));
  }

  void main() {
    #ifdef OUTLINE
      gl_FragColor = vec4(0.069,0.047,0.15,1.0);
    #else
      vec3 normal = normalize(n);
      if (tint.a < -1.5) {
        gl_FragColor = vec4(visor(normal), 1.0);
        return;
      }
      float key = dot(normal, normalize(vec3(-0.44,0.76,0.62)));
      float rim = 1.0 - max(0.0,normal.z);
      #ifdef PADDED
        vec3 shade = vec3(0.78, 0.74, 0.88);
        gl_FragColor = vec4(tint.rgb * mix(shade, vec3(1.0), smoothstep(-0.9, 0.48, key)), 1.0);
        return;
      #endif
      vec3 shadow = tint.rgb * vec3(0.56,0.48,0.72) + vec3(0.033,0.016,0.06);
      vec3 color = mix(shadow, tint.rgb, smoothstep(0.05,0.105,key));
      color *= 0.9 + 0.11 * smoothstep(0.49,0.55,key);
      color += vec3(0.115,0.102,0.16) * smoothstep(0.85,0.91,key);
      color += mix(vec3(0.1,0.44,0.51),vec3(0.59,0.14,0.33),step(0.0,normal.x))
        * smoothstep(0.51,0.87,rim);
      gl_FragColor = vec4(tint.a < 0.0 ? tint.rgb : color,1.0);
    #endif
  }
`

export function inks() {
  const blink = { value: 1 }
  const shader = { vertexShader, fragmentShader, uniforms: { blink } }
  const color = new ShaderMaterial(shader)
  const padded = new ShaderMaterial({ ...shader, defines: { PADDED: 1 } })
  const line = new ShaderMaterial({ ...shader, defines: { OUTLINE: 1 }, side: BackSide })
  return { color, padded, line, blink }
}

// Bake all panels on a rigid part into one geometry, with a second pass for the ink.
export class Part extends Group {
  padded = false
  private positions: number[] = []
  private normals: number[] = []
  private paint: number[] = []
  private indices: number[] = []

  private bake(geo: BufferGeometry, color: string, at: Vec, rotate: Vec, line: number) {
    const hex = parseInt(color.slice(1), 16)
    const r = (hex >> 16) / 255
    const g = ((hex >> 8) & 255) / 255
    const b = (hex & 255) / 255
    if (rotate !== origin)
      geo.applyMatrix4(new Matrix4().makeRotationFromEuler(new Euler(...rotate)))
    geo.translate(...at)
    const offset = this.positions.length / 3
    const points = geo.getAttribute('position')
    const normals = geo.getAttribute('normal')
    for (let i = 0; i < points.count; i++) {
      this.positions.push(points.getX(i), points.getY(i), points.getZ(i))
      this.normals.push(normals.getX(i), normals.getY(i), normals.getZ(i))
      this.paint.push(r, g, b, line)
    }
    const index = geo.index
    if (index) {
      for (let i = 0; i < index.count; i++) this.indices.push(index.getX(i) + offset)
    } else {
      for (let i = 0; i < points.count; i++) this.indices.push(i + offset)
    }
    geo.dispose()
  }

  oval(color: string, at: Vec, size: Vec, line = 0, rotate = origin) {
    const detail = Math.max(...size) > 38 ? 40 : 16
    this.bake(new SphereGeometry(1, detail, detail * 0.6).scale(...size), color, at, rotate, line)
  }

  panel(color: string, at: Vec, size: Vec, rotate = origin, line = 0, radius = 2) {
    this.bake(new RoundedBoxGeometry(...size, 1, radius), color, at, rotate, line)
  }

  capsule(color: string, length: number, radius: number, line = 0) {
    this.bake(new CapsuleGeometry(radius, length, 3, 10), color, [0, -length / 2, 0], origin, line)
  }

  patch(color: string, at: Vec, outline: Offset[], depth = 1, line = 0, rotate = origin) {
    const path = new Shape()
    path.moveTo(...outline[0])
    for (const point of outline.slice(1)) path.lineTo(...point)
    path.closePath()
    const bevel = Math.min(2.5, depth * 0.32)
    const shape = new ExtrudeGeometry(path, {
      depth,
      bevelThickness: bevel,
      bevelSize: bevel,
      bevelSegments: 2,
    })
    this.bake(shape, color, at, rotate, line)
  }

  seam(color: string, points: Vec[], radius: number, line = 0) {
    const path = new CatmullRomCurve3(points.map((v) => new Vector3(...v)))
    const pipe = new TubeGeometry(path, points.length * 2, radius, 6)
    this.bake(pipe, color, origin, origin, line)
  }

  // Stacked elliptic sections, optionally limited to an angular strip of fabric.
  loft(color: string, rings: Ring[], line = 0, start = 0, end = tau) {
    const closed = end - start >= tau - 1e-4
    const count = closed ? 28 : Math.max(4, Math.ceil((end - start) * 5))
    const stride = closed ? count : count + 1
    const pos = []
    const faces = []
    for (const [j, [y, w, d = w, z = 0]] of rings.entries()) {
      for (let i = 0; i < stride; i++) {
        const angle = start + ((end - start) * i) / count
        pos.push(w * Math.sin(angle), y, z + d * Math.cos(angle))
        if (j && i < count) {
          const a = (j - 1) * stride + i
          const b = (j - 1) * stride + ((i + 1) % stride)
          faces.push(a, b, a + stride, b, b + stride, a + stride)
        }
      }
    }
    if (closed) {
      const k = (rings.length - 1) * stride
      for (let i = 1; i < stride - 1; i++) faces.push(0, i + 1, i, k, k + i, k + i + 1)
    }
    const geo = new BufferGeometry()
    geo.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3))
    geo.setIndex(faces)
    geo.computeVertexNormals()
    this.bake(geo, color, origin, origin, line)
  }

  finish(materials: ReturnType<typeof inks>) {
    const geo = new BufferGeometry()
    geo.setAttribute('position', new BufferAttribute(new Float32Array(this.positions), 3))
    geo.setAttribute('normal', new BufferAttribute(new Float32Array(this.normals), 3))
    geo.setAttribute('paint', new BufferAttribute(new Float32Array(this.paint), 4))
    geo.setIndex(this.indices)
    this.add(new Mesh(geo, this.padded ? materials.padded : materials.color))
    if (this.paint.some((x, i) => i % 4 === 3 && x > 0)) this.add(new Mesh(geo, materials.line))
    this.positions = []
    this.normals = []
    this.paint = []
    this.indices = []
    return geo
  }
}
