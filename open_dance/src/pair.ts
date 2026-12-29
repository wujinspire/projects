import type { Capture } from './camera'
import { t } from './i18n'
import { empty } from './score'
import type { PlayerMode, Scoring } from './score'

type Side = 'offer' | 'answer'
export type Command = {
  action: string
  song?: number
  score?: number
  second?: number
  mode?: PlayerMode
  selection?: PlayerMode
  visible?: number
  captured?: number[]
  beats?: number
  autoDuo?: boolean
  scoring?: Scoring
  next?: number
  move?: string
  photos?: string[]
  seconds?: number
  autoplay?: boolean
  rest?: boolean
  hold?: boolean
}

export function connect(
  room: string,
  role: Side,
  onStatus: (message: string) => void,
  receive?: Capture,
  control?: (message: Command) => void,
  preview?: (image: string | null) => void,
) {
  const pc = new RTCPeerConnection({ iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] })
  const controller = new AbortController()
  const { signal } = controller
  const channel = pc.createDataChannel('dance', { negotiated: true, id: 0 })
  const mirror = pc.createDataChannel('mirror', {
    negotiated: true,
    id: 1,
    maxRetransmits: 0,
  })
  let rtt = 0
  let ping = 0
  const timeout = window.setTimeout(
    () => close(t('Pairing timed out. Scan again.', '配对已超时，请重新扫码')),
    110_000,
  )

  function close(message = '') {
    if (signal.aborted) return
    controller.abort()
    clearInterval(ping)
    clearTimeout(timeout)
    mirror.close()
    channel.close()
    pc.close()
    if (message) onStatus(message)
  }

  window.addEventListener('pagehide', () => close(), { signal })

  function send(data: object) {
    if (channel.readyState !== 'open') return
    if (channel.bufferedAmount >= 32000 && !('action' in data)) return
    channel.send(JSON.stringify(data))
  }

  function sendPreview(image: string) {
    if (mirror.readyState !== 'open' || mirror.bufferedAmount || channel.bufferedAmount) return
    if (image.length < 60_000) mirror.send(image)
  }

  mirror.onmessage = ({ data }) => {
    if (typeof data === 'string' && data.startsWith('data:image/jpeg;base64,')) preview?.(data)
  }

  channel.onopen = () => {
    clearTimeout(timeout)
    onStatus('')
    if (receive) ping = window.setInterval(() => send({ ping: performance.now() }), 2000)
  }
  channel.onmessage = ({ data }) => {
    const msg = JSON.parse(data)
    if (msg.ping) send({ pong: msg.ping })
    if (msg.pong) rtt = performance.now() - msg.pong
    if (msg.frame) receive?.([msg.frame, msg.partner ?? empty], msg.latency + rtt / 2)
    if (msg.action === 'preview-on') preview?.('')
    if (msg.action === 'preview-off') preview?.(null)
    if (msg.action) control?.(msg)
  }
  channel.onclose = () => close(t('Disconnected. Scan again.', '连接已断开，请重新扫码'))
  pc.onconnectionstatechange = () => {
    if (['disconnected', 'failed'].includes(pc.connectionState))
      close(t('Connection lost. Scan again.', '网络中断，请重新扫码'))
  }
  const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

  async function signalData(type: Side, sdp?: string) {
    const response = await fetch('/api/pair', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ room, type, sdp }),
      signal,
    })
    if (!response.ok) throw new Error('Cannot pair')
    return response.json()
  }

  async function read(type: Side) {
    while (!signal.aborted) {
      const sdp = await signalData(type)
      if (sdp) return pc.setRemoteDescription({ type, sdp })
      await wait(1350)
    }
  }

  async function pair() {
    if (role === 'answer') await read('offer')
    await pc.setLocalDescription()
    for (let i = 0; pc.iceGatheringState !== 'complete' && i < 30; i++) await wait(100)
    await signalData(role, pc.localDescription!.sdp)
    if (role === 'offer') await read('answer')
  }

  pair().catch(() =>
    close(
      t(
        'Pairing failed. Join the same Wi-Fi and scan again.',
        '配对失败，请确认在同一 Wi-Fi 下重试',
      ),
    ),
  )
  return { send, sendPreview, close }
}
