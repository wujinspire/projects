import { Camera, Check, RefreshCw, ScanFace, Smartphone, X } from 'lucide-react'
import QRCode from 'qrcode'
import { useEffect, useRef, useState } from 'react'

import { camera } from './camera'
import type { Capture } from './camera'
import { connect } from './pair'
import { empty, guidance } from './score'
import type { Frame } from './score'

export function useStayAwake() {
  useEffect(() => {
    if (!navigator.wakeLock) return
    let lock: WakeLockSentinel | undefined
    let stopped = false
    const keep = () => {
      if (document.hidden || (lock && !lock.released)) return
      navigator.wakeLock.request('screen').then(
        (value) => {
          if (stopped) void value.release()
          else lock = value
        },
        () => {},
      )
    }
    keep()
    document.addEventListener('visibilitychange', keep)
    return () => {
      stopped = true
      document.removeEventListener('visibilitychange', keep)
      void lock?.release()
    }
  }, [])
}

export function useCamera(active: boolean, receive: Capture) {
  const video = useRef<HTMLVideoElement>(null)
  const [status, setStatus] = useState('等待摄像头')
  const [retry, setRetry] = useState(0)
  const fn = useRef(receive)
  fn.current = receive
  useEffect(() => {
    if (active) return camera(video.current!, (...args) => fn.current(...args), setStatus)
  }, [active, retry])
  return { video, status, retry: () => setRetry((n) => n + 1) }
}

export function usePair(active: boolean, capture: Capture, control: (action: string) => void) {
  const [status, setStatus] = useState('等待手机扫码')
  const [room, setRoom] = useState('')
  const fn = useRef({ capture, control })
  fn.current = { capture, control }
  const peer = useRef<ReturnType<typeof connect> | null>(null)
  const refresh = () => {
    setStatus('等待手机扫码')
    setRoom(crypto.randomUUID().replaceAll('-', ''))
  }
  useEffect(() => {
    if (active) refresh()
    else setRoom('')
  }, [active])
  useEffect(() => {
    if (!active || !room) return
    const link = connect(
      room,
      'offer',
      setStatus,
      (...args) => fn.current.capture(...args),
      (action) => fn.current.control(action),
    )
    peer.current = link
    return () => link.close()
  }, [active, room])
  return { room, status, refresh, peer }
}

export function Code({ room }: { room: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const url = location.origin + '/#phone=' + room
  useEffect(() => {
    if (room) void QRCode.toCanvas(ref.current, url, { width: 220, margin: 3 })
  }, [room, url])
  return (
    <a href={url} target="_blank" rel="noreferrer" aria-label="打开手机端">
      <canvas className="qr" ref={ref} />
    </a>
  )
}

export function Signal({ frame }: { frame: Frame }) {
  return (
    <div className="signals">
      <span className={frame.body ? 'ok' : ''}>
        <Camera />
        {frame.body ? '人体已识别' : '等待身体入镜'}
      </span>
      <span className={frame.face ? 'ok' : ''}>
        <ScanFace />
        {frame.face ? (frame.facing ? '人脸正面入镜' : '已检测到人脸') : '未检测到人脸'}
      </span>
    </div>
  )
}

export function Phone({ room }: { room: string }) {
  useStayAwake()
  const [enabled, setEnabled] = useState(false)
  const [connection, setConnection] = useState('正在连接大屏…')
  const [frame, setFrame] = useState(empty)
  const [action, setAction] = useState('setup')
  const playing = action === 'playing'
  const link = useRef<ReturnType<typeof connect> | null>(null)
  const done = action === 'done'
  const cam = useCamera(enabled && !connection && !done, (frame, latency) => {
    link.current?.send({ frame, latency })
    setFrame(frame)
  })
  useEffect(() => {
    const peer = connect(room, 'answer', setConnection, undefined, (value) => {
      setAction(value)
      if (value === 'done') setFrame(empty)
    })
    link.current = peer
    return () => peer.close()
  }, [room])
  const stop = () => {
    link.current?.close()
    location.replace('/')
  }
  return (
    <main className="center phone">
      <div className="sheet">
        <button className="circle close" onClick={stop} aria-label="退出配对">
          <X />
        </button>
        <div className="kicker">
          <Smartphone /> PHONE CAMERA
        </div>
        <h2>手机摄像头</h2>
        <p>{connection || '大屏已连接 · 把手机靠在大屏旁，前置镜头朝向自己。'}</p>
        {!connection && !enabled && (
          <button className="primary" onClick={() => setEnabled(true)}>
            <Camera /> 开启摄像头
          </button>
        )}
        <video
          muted
          autoPlay
          playsInline
          ref={cam.video}
          hidden={!enabled || !!connection || done}
          className={playing ? 'capture' : 'mirror'}
          aria-label="镜像预览"
          aria-hidden={playing}
        />
        {done && !connection && (
          <>
            <p>本曲结束，摄像头已关闭。选下一首后重新开启。</p>
            <button className="primary" onClick={() => link.current?.send({ action: 'next' })}>
              下一首
            </button>
          </>
        )}
        {enabled && !connection && !done && (
          <>
            <Signal frame={frame} />
            <p className="feedback">
              {cam.status ||
                guidance(frame.body, frame.face) ||
                (action === 'setup'
                  ? '请看大屏，双手直举 1 秒开始。'
                  : playing
                    ? '全身已入镜，请看大屏跟跳。'
                    : '大屏已暂停。')}
            </p>
            {cam.status.includes('请') && !cam.status.includes('允许') && (
              <button className="secondary" onClick={cam.retry}>
                <RefreshCw />
                重试
              </button>
            )}
            {action === 'paused' && (
              <button className="primary" onClick={() => link.current?.send({ action: 'resume' })}>
                继续
              </button>
            )}
            {playing && (
              <button className="primary" onClick={() => link.current?.send({ action: 'pause' })}>
                暂停
              </button>
            )}
          </>
        )}
        <p className="note">视频只在手机上处理，请保持此页面亮屏。</p>
        <button className="text" onClick={stop}>
          <Check /> 结束连接
        </button>
      </div>
    </main>
  )
}
