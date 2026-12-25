import {
  Camera,
  Check,
  Monitor,
  RefreshCw,
  ScanFace,
  Smartphone,
  SwitchCamera,
  X,
} from 'lucide-react'
import QRCode from 'qrcode'
import { useEffect, useRef, useState } from 'react'

import { camera } from './camera'
import type { Capture } from './camera'
import { levels, songs } from './catalog'
import { connect } from './pair'
import type { Command } from './pair'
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

export function useCamera(active: boolean, receive?: Capture) {
  const video = useRef<HTMLVideoElement>(null)
  const [streaming, setStreaming] = useState(false)
  const [status, setStatus] = useState('等待摄像头')
  const [retryable, setRetryable] = useState(false)
  const [retry, setRetry] = useState(0)
  const [device, setDevice] = useState('')
  const fn = useRef(receive)
  fn.current = receive
  const scoring = !!receive
  useEffect(() => {
    if (!active) return
    return camera(
      video.current!,
      (message, error = false) => {
        setStatus(message)
        setRetryable(error)
      },
      scoring ? (...args) => fn.current?.(...args) : undefined,
      device,
    )
  }, [active, retry, scoring, device])
  const videoProps = {
    ref: video,
    autoPlay: true,
    playsInline: true,
    muted: true,
    'aria-label': '镜像预览',
    onPlaying: () => setStreaming(true),
    onEmptied: () => setStreaming(false),
  }
  return {
    video,
    videoProps,
    streaming,
    status,
    retryable,
    device,
    setDevice,
    retry: () => {
      if (!video.current?.srcObject) setDevice('')
      setRetry((n) => n + 1)
    },
  }
}

export function CameraPicker({
  cam,
  onSwitch,
}: {
  cam: ReturnType<typeof useCamera>
  onSwitch?: () => void
}) {
  const [inputs, setInputs] = useState<MediaDeviceInfo[]>([])
  const [current, setCurrent] = useState('')
  useEffect(() => {
    const media = navigator.mediaDevices
    if (!cam.streaming || !media?.enumerateDevices) return
    const stream = cam.video.current?.srcObject as MediaStream | null
    setCurrent(stream?.getVideoTracks()[0]?.getSettings().deviceId ?? '')
    let active = true
    const refresh = () =>
      media.enumerateDevices().then(
        (devices) => {
          if (active) setInputs(devices.filter((d) => d.kind === 'videoinput' && d.deviceId))
        },
        () => {},
      )
    void refresh()
    media.addEventListener('devicechange', refresh)
    return () => {
      active = false
      media.removeEventListener('devicechange', refresh)
    }
  }, [cam.streaming, cam.video, cam.device])
  if (inputs.length < 2) return null
  return (
    <label className="camera-choice">
      <SwitchCamera /> 切换镜头
      <select
        aria-label="选择摄像头"
        value={cam.device || current}
        onChange={(e) => {
          onSwitch?.()
          cam.setDevice(e.target.value)
        }}
      >
        {inputs.map((item, i) => (
          <option key={item.deviceId} value={item.deviceId}>
            {item.label || '摄像头 ' + (i + 1)}
          </option>
        ))}
      </select>
    </label>
  )
}

export function CameraView({
  cam,
  visible,
}: {
  cam: ReturnType<typeof useCamera>
  visible: boolean
}) {
  const live = visible && cam.streaming
  return (
    <>
      <video {...cam.videoProps} className={live ? 'mirror' : 'capture'} aria-hidden={!live} />
      {visible && !live && (
        <div className="waiting-preview" role="status">
          {cam.status || '等待摄像头画面…'}
        </div>
      )}
    </>
  )
}

export function usePair(active: boolean, capture: Capture, control: (message: Command) => void) {
  const [status, setStatus] = useState('等待手机扫码')
  const [room, setRoom] = useState('')
  const [preview, setPreview] = useState<string | null>(null)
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
    let expiry = 0
    const link = connect(
      room,
      'offer',
      setStatus,
      (...args) => fn.current.capture(...args),
      (message) => fn.current.control(message),
      (image) => {
        clearTimeout(expiry)
        setPreview((current) => (image && current === null ? null : image))
        if (image) expiry = window.setTimeout(() => setPreview((current) => current && ''), 1200)
      },
    )
    peer.current = link
    return () => {
      clearTimeout(expiry)
      setPreview(null)
      link.close()
    }
  }, [active, room])
  return { room, status, refresh, peer, preview }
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
  let face = frame.face ? (frame.facing ? '人脸正面入镜' : '已检测到人脸') : '未检测到人脸'
  if (frame.faceStatus === 'loading') face = '人脸加载中'
  if (frame.faceStatus === 'unavailable') face = '人脸提示不可用'
  return (
    <div className="signals">
      <span className={frame.body ? 'ok' : ''}>
        <Camera />
        {frame.body ? '人体已识别' : '等待身体入镜'}
      </span>
      <span className={frame.face ? 'ok' : ''}>
        <ScanFace />
        {face}
      </span>
    </div>
  )
}

export function Phone({ room }: { room: string }) {
  useStayAwake()
  const [enabled, setEnabled] = useState(false)
  const [sharing, setSharing] = useState(false)
  const [hidden, setHidden] = useState(false)
  const [connection, setConnection] = useState('正在连接大屏…')
  const [frame, setFrame] = useState(empty)
  const [{ action, song, score, next }, setCommand] = useState<Command>({ action: 'setup' })
  const ready = action === 'ready' || action === 'resume-ready'
  const playing = action === 'playing'
  const link = useRef<ReturnType<typeof connect> | null>(null)
  const done = action === 'done'
  const active = enabled && !connection && !done
  const cam = useCamera(active, (frame, latency) => {
    link.current?.send({ frame, latency })
    setFrame(frame)
  })
  useEffect(() => {
    const peer = connect(room, 'answer', setConnection, undefined, (message) => {
      if (message.action === 'mirror-hide' || message.action === 'mirror-show') {
        setHidden(message.action === 'mirror-hide')
        return
      }
      setCommand(message)
      if (message.action === 'done') setFrame(empty)
    })
    link.current = peer
    return () => peer.close()
  }, [room])
  const canPreview = active && cam.streaming
  useEffect(() => {
    if (!active || !cam.status) return
    link.current?.send({ action: cam.retryable ? 'camera-lost' : 'camera-loading' })
  }, [active, cam.status, cam.retryable])
  useEffect(() => {
    if (!playing || !active) return
    const pauseWhenHidden = () => {
      if (document.hidden) link.current?.send({ action: 'pause' })
    }
    pauseWhenHidden()
    document.addEventListener('visibilitychange', pauseWhenHidden)
    return () => document.removeEventListener('visibilitychange', pauseWhenHidden)
  }, [playing, active])
  useEffect(() => {
    if (!sharing) return
    if (!canPreview) {
      setSharing(false)
      return
    }
    const peer = link.current!
    peer.send({ action: 'preview-on' })
    return () => peer.send({ action: 'preview-off' })
  }, [sharing, canPreview])
  useEffect(() => {
    if (!sharing || !canPreview || hidden) return
    const peer = link.current!
    const video = cam.video.current!
    const canvas = document.createElement('canvas')
    const ctx = canvas.getContext('2d')!
    const timer = window.setInterval(
      () => {
        if (document.hidden || video.readyState < 2) return
        const scale = Math.min(
          1,
          (playing ? 320 : 480) / Math.max(video.videoWidth, video.videoHeight),
        )
        const width = Math.round(video.videoWidth * scale)
        const height = Math.round(video.videoHeight * scale)
        if (canvas.width !== width) canvas.width = width
        if (canvas.height !== height) canvas.height = height
        ctx.drawImage(video, 0, 0, width, height)
        let preview = canvas.toDataURL('image/jpeg', 0.55)
        if (preview.length >= 60_000) preview = canvas.toDataURL('image/jpeg', 0.2)
        peer.sendPreview(preview)
      },
      playing ? 80 : 150,
    )
    return () => clearInterval(timer)
  }, [sharing, canPreview, hidden, playing, cam.video])
  const stop = () => {
    link.current?.close()
    location.replace('/')
  }
  return (
    <main className="center phone">
      <div className={active ? 'sheet mirror-layout' : 'sheet'}>
        <button className="circle close" onClick={stop} aria-label="退出配对">
          <X />
        </button>
        <video
          {...cam.videoProps}
          hidden={!active}
          className={active ? 'mirror' : 'capture'}
          aria-hidden={!active}
        />
        <section>
          {!active && (!done || connection) && (
            <>
              <div className="kicker">
                <Smartphone /> PHONE CAMERA
              </div>
              <h2>手机摄像头</h2>
              <p>{connection || '大屏已连接 · 把手机靠在大屏旁，前置镜头朝向自己。'}</p>
            </>
          )}
          {!connection && !enabled && (
            <button className="primary" onClick={() => setEnabled(true)}>
              <Camera /> 开启摄像头
            </button>
          )}
          {done && !connection && (
            <>
              <div className="kicker">{songs.find((track) => track.id === song)?.title}</div>
              <h2>{score} 分</h2>
              <p>摄像头已关闭，选歌后重新开启。</p>
              <div className="twins">
                <button
                  className="secondary"
                  onClick={() => link.current?.send({ action: 'select', song })}
                >
                  再跳一次
                </button>
                {next && (
                  <button
                    className="primary"
                    onClick={() => link.current?.send({ action: 'next' })}
                  >
                    下一首
                  </button>
                )}
              </div>
              <select
                className="secondary phone-pick"
                aria-label="手机选歌"
                value=""
                onChange={(e) => link.current?.send({ action: 'select', song: +e.target.value })}
              >
                <option value="" disabled>
                  选择其他舞曲
                </option>
                {songs.map((track) => (
                  <option key={track.id} value={track.id}>
                    {track.title} · {levels[track.level]}
                  </option>
                ))}
              </select>
            </>
          )}
          {active && (
            <>
              {!cam.status && <Signal frame={frame} />}
              <p className="feedback" role="status">
                {cam.status ||
                  guidance(frame.body, frame.face) ||
                  (ready || action === 'setup'
                    ? '双手举高 1 秒，自动开跳'
                    : playing
                      ? '全身已入镜，请看大屏跟跳。'
                      : '大屏已暂停。')}
              </p>
              <div className="phone-actions">
                {!playing && <CameraPicker cam={cam} onSwitch={() => setSharing(false)} />}
                {ready && !cam.status && (
                  <button
                    className="primary"
                    onClick={() => link.current?.send({ action: 'start' })}
                  >
                    {action === 'resume-ready' ? '继续跟跳' : '开始跟跳'}
                  </button>
                )}
                {canPreview && (
                  <button
                    className="secondary"
                    aria-pressed={sharing}
                    onClick={() => {
                      setHidden(false)
                      setSharing(!sharing)
                    }}
                  >
                    <Monitor />
                    {sharing ? '关闭大屏预览' : '开启大屏预览'}
                  </button>
                )}
                {cam.retryable && (
                  <button className="secondary" onClick={cam.retry}>
                    <RefreshCw />
                    重试
                  </button>
                )}
                {action === 'paused' && !cam.status && (
                  <button
                    className="primary"
                    onClick={() => link.current?.send({ action: 'resume' })}
                  >
                    继续
                  </button>
                )}
                {playing && (
                  <button
                    className="primary"
                    onClick={() => link.current?.send({ action: 'pause' })}
                  >
                    暂停
                  </button>
                )}
              </div>
            </>
          )}
          {active && (
            <p className="note">
              {!canPreview
                ? '动作在手机上识别，请保持此页面亮屏。'
                : !sharing
                  ? '镜像仅手机可见，请保持此页面亮屏。'
                  : hidden
                    ? '大屏已隐藏小窗，画面传输已暂停。'
                    : '已向配对大屏共享镜像，本曲结束自动关闭。'}
            </p>
          )}
          <button className="text" onClick={stop}>
            <Check /> 结束连接
          </button>
        </section>
      </div>
    </main>
  )
}
