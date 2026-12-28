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
import { Diagnostics, logEvent, logRound } from './Diagnostics'
import { cameraHint, confirmedCount, startPrompt } from './duo'
import { restLabel, restSeconds } from './gestures'
import { connect } from './pair'
import type { Command } from './pair'
import { portraitNotice, RoundPortraits, validPortrait, withoutPhoto } from './portraits'
import { nobody, scoringNames, solo } from './score'
import type { Frame, PlayerMode, Players, Scoring } from './score'

export function useTracker<T>(create: () => T) {
  const tracker = useRef<T | null>(null)
  if (tracker.current === null) tracker.current = create()
  return tracker as { current: T }
}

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

export function useCamera(
  active: boolean,
  receive?: Capture,
  mode: PlayerMode = 'solo',
  photos = false,
) {
  const video = useRef<HTMLVideoElement>(null)
  const [streaming, setStreaming] = useState(false)
  const [status, setStatus] = useState('等待摄像头')
  const [retryable, setRetryable] = useState(false)
  const [retry, setRetry] = useState(0)
  const [device, setDevice] = useState('')
  const fn = useRef({ receive, mode, photos })
  fn.current = { receive, mode, photos }
  const scoring = !!receive
  useEffect(() => {
    if (!active) return
    return camera(
      video.current!,
      (message, error = false) => {
        setStatus(message)
        setRetryable(error)
        if (error) logEvent(message)
        if (!message && scoring) logEvent('摄像头 · 动作识别就绪')
      },
      scoring ? (...args) => fn.current.receive?.(...args) : undefined,
      device,
      () => fn.current.mode,
      () => fn.current.photos,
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
  const practice = useRef<() => void>(null)
  const drill = useRef<typeof fn.current | null>(null)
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
      (...args) => (drill.current ?? fn.current).capture(...args),
      (message) => (drill.current ?? fn.current).control(message),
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
  return { room, status, refresh, peer, preview, practice, drill }
}

export type PhoneLink = ReturnType<typeof usePair>

export function PhoneMirror({ preview }: Pick<PhoneLink, 'preview'>) {
  return preview ? (
    <img className="mirror" alt="手机镜像预览" src={preview} />
  ) : (
    <div className="waiting-preview">等待手机画面…</div>
  )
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

export function PlaySettings({
  mode,
  detected,
  scoring,
  onMode,
  onScoring,
}: {
  mode: PlayerMode
  detected?: number
  scoring: Scoring
  onMode: (mode: PlayerMode) => void
  onScoring: (scoring: Scoring) => void
}) {
  return (
    <div className="play-settings">
      <div role="group" aria-label="跟跳人数">
        {(['auto', 'solo', 'duo'] as const).map((option, i) => (
          <button
            key={option}
            aria-label={option === 'auto' ? '自动' : undefined}
            aria-pressed={mode === option}
            onClick={() => onMode(option)}
          >
            {['自动', '单人', '双人'][i]}
            {mode === 'auto' && option === mode && detected && ' · ' + detected + '人'}
          </button>
        ))}
      </div>
      <div role="group" aria-label="评分模式">
        {(['relaxed', 'strict'] as const).map((option) => (
          <button key={option} aria-pressed={scoring === option} onClick={() => onScoring(option)}>
            {scoringNames[option]}
          </button>
        ))}
      </div>
    </div>
  )
}

function faceLabel(frame: Frame) {
  let face = frame.face ? (frame.facing ? '人脸正面入镜' : '已检测到人脸') : '未检测到人脸'
  if (frame.faceStatus === 'loading') face = '人脸加载中'
  if (frame.faceStatus === 'unavailable') face = '人脸提示不可用'
  return face
}

export function Signal({ players, duo }: { players: Players; duo: boolean }) {
  if (duo)
    return (
      <div className="player-signals">
        {players.map((player, i) => (
          <section key={i} className={'seat p' + (i + 1)} aria-label={'P' + (i + 1) + ' 识别状态'}>
            <strong>{i ? 'P2 右侧' : 'P1 左侧'}</strong>
            <span className={player.body ? 'ok' : ''}>
              <Camera /> {player.body ? '已入镜' : '等待入镜'}
            </span>
            <span className={player.face ? 'ok' : ''}>
              <ScanFace /> {faceLabel(player)}
            </span>
          </section>
        ))}
      </div>
    )
  const frame = solo(players)
  return (
    <div className="signals">
      <span className={frame.body ? 'ok' : ''}>
        <Camera />
        {frame.body ? '人体已识别' : '等待身体入镜'}
      </span>
      <span className={frame.face ? 'ok' : ''}>
        <ScanFace />
        {faceLabel(frame)}
      </span>
    </div>
  )
}

export function Portrait({ src, player = 1 }: { src?: string; player?: number }) {
  const label = 'P' + player + ' 结算头像'
  return validPortrait(src) ? (
    <img className="portrait" src={src} alt={label} draggable={false} />
  ) : (
    <span
      className="portrait fallback"
      role="img"
      aria-label={label + (src === '' ? '未拍到' : '未显示')}
    >
      <ScanFace />
    </span>
  )
}

export function Phone({ room }: { room: string }) {
  useStayAwake()
  const [enabled, setEnabled] = useState(false)
  const [{ rest, seconds, hold, autoplay }, setBreak] = useState<Command>({ action: 'countdown' })
  const [sharing, setSharing] = useState(false)
  const [shareFace, setShareFace] = useState(true)
  const portraits = useTracker(() => new RoundPortraits())
  const allowFace = useRef(shareFace)
  allowFace.current = shareFace
  const [hidden, setHidden] = useState(false)
  const [drill, setDrill] = useState('')
  const [checking, setChecking] = useState(false)
  const [connection, setConnection] = useState('正在连接大屏…')
  const [players, setPlayers] = useState<Players>(nobody)
  const [mode, setMode] = useState<PlayerMode>('auto')
  const [autoDuo, setAutoDuo] = useState(false)
  const [scoring, setScoring] = useState<Scoring>('relaxed')
  const [points, setPoints] = useState([0, 0])
  const [{ action, song, score, second, next }, setCommand] = useState<Command>({ action: 'setup' })
  const duo = (mode === 'duo' || (mode === 'auto' && autoDuo)) && !checking
  const displayMode = checking ? 'solo' : duo ? 'duo' : mode
  const ready = action === 'ready' || action === 'resume-ready'
  const playing = action === 'playing'
  const moving = playing || checking
  const link = useRef<ReturnType<typeof connect> | null>(null)
  const done = action === 'done'
  const photos = done ? portraits.current.results(second !== undefined) : []
  const photoNote = portraitNotice(photos, !shareFace)
  const active = enabled && !connection && (!done || checking || !!rest)
  const live = active && (!done || checking)
  const breaks = !!rest && done && !drill
  const cam = useCamera(
    active,
    (pair, latency) => {
      if (playing || ready || action === 'setup')
        portraits.current.observe(pair, duo, performance.now())
      const frame = withoutPhoto(pair[0]),
        partner = withoutPhoto(pair[1])
      link.current?.send({ frame, partner, latency })
      setPlayers([frame, partner])
    },
    checking ? 'solo' : mode,
    playing || ready || action === 'setup',
  )
  useEffect(() => {
    const peer = connect(room, 'answer', setConnection, undefined, (message) => {
      if (message.action === 'countdown') {
        setBreak(message)
        return
      }
      if (message.mode) setMode(message.mode)
      if (message.scoring) setScoring(message.scoring)
      if (message.action === 'settings') {
        setAutoDuo(!!message.autoDuo)
        return
      }
      if (message.action === 'scores' || message.action === 'playing') {
        setPoints([message.score ?? 0, message.second ?? 0])
        if (message.action === 'scores') return
      }
      if (message.action === 'mirror-hide' || message.action === 'mirror-show') {
        setHidden(message.action === 'mirror-hide')
        return
      }
      if (message.action === 'drill' || message.action === 'drill-end') {
        setDrill(message.move ?? '')
        setChecking(false)
        return
      }
      if (message.action === 'check-off') {
        setChecking(false)
        return
      }
      logRound(message)
      setCommand(message)
      if (message.action === 'setup') portraits.current = new RoundPortraits()
      if (message.action === 'done') {
        setPlayers(nobody)
        setBreak({ action: 'countdown', rest: message.rest, seconds: restSeconds })
        if (!message.rest) setSharing(false)
        peer.send({
          action: 'portraits',
          song: message.song,
          photos: allowFace.current ? portraits.current.results(message.second !== undefined) : [],
        })
      }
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
    if (!sharing || !canPreview || hidden || !live) return
    const peer = link.current!
    const video = cam.video.current!
    const canvas = document.createElement('canvas')
    const ctx = canvas.getContext('2d')!
    const timer = window.setInterval(
      () => {
        if (document.hidden || video.readyState < 2) return
        const scale = Math.min(
          1,
          (moving ? 320 : 480) / Math.max(video.videoWidth, video.videoHeight),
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
      moving ? 80 : 150,
    )
    return () => clearInterval(timer)
  }, [sharing, canPreview, hidden, moving, cam.video, live])
  const stop = () => {
    link.current?.close()
    location.replace('/')
  }
  return (
    <main className="center phone">
      <div className={live ? 'sheet mirror-layout' : 'sheet'}>
        <button className="circle close" onClick={stop} aria-label="退出配对">
          <X />
        </button>
        <video
          {...cam.videoProps}
          hidden={!live}
          className={live ? 'mirror' : 'capture'}
          aria-hidden={!live}
        />
        <section className={done && !connection && !drill ? 'phone-result' : undefined}>
          {!active && (!done || connection) && (
            <>
              <div className="kicker">
                <Smartphone /> PHONE CAMERA
              </div>
              <h2>手机摄像头</h2>
              <p>
                {connection ||
                  (duo
                    ? '大屏已连接 · 手机横放，两人分站画面左右。'
                    : '大屏已连接 · 把手机靠在大屏旁，前置镜头朝向自己。')}
              </p>
            </>
          )}
          {!connection && !enabled && (
            <>
              <label className="face-choice">
                <input
                  type="checkbox"
                  checked={shareFace}
                  onChange={(e) => setShareFace(e.target.checked)}
                />
                结算时把本局头像发到配对大屏
              </label>
              <p className="note">每位玩家一张，仅保留到换歌或退出。</p>
              <button className="primary" onClick={() => setEnabled(true)}>
                <Camera /> 开启摄像头
              </button>
            </>
          )}
          {done && !connection && !drill && (
            <>
              <div className="kicker">{songs.find((track) => track.id === song)?.title}</div>
              {second !== undefined ? (
                <h2 className="pair-totals">
                  <span className="p1">
                    <Portrait src={photos[0]} />
                    P1 {score}
                  </span>
                  <span className="p2">
                    <Portrait player={2} src={photos[1]} />
                    P2 {second}
                  </span>
                </h2>
              ) : (
                <h2>
                  <Portrait src={photos[0]} />
                  {score} 分
                </h2>
              )}
              {breaks ? (
                <div className="break-note">
                  <b>{restLabel(seconds, hold)}</b>
                  <strong>{songs.find((t) => t.id === next)?.title}</strong>
                  {photoNote && <span>{photoNote}</span>}
                  <span>举双手开始 · 交叉暂停 · 摆手换歌</span>
                  <div className="twins">
                    <button
                      className="text"
                      onClick={() => link.current?.send({ action: hold ? 'unhold' : 'hold' })}
                    >
                      {hold ? '恢复连播' : '暂停连播'}
                    </button>
                    <button
                      className="text"
                      onClick={() => link.current?.send({ action: 'rest-stop' })}
                    >
                      关闭镜头
                    </button>
                  </div>
                </div>
              ) : (
                <p>
                  {photoNote && photoNote + ' · '}
                  摄像头已关闭，选歌后重新开启。
                </p>
              )}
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
          {drill && !connection && !checking && (
            <>
              <div className="kicker">分段练习 · 8 拍循环</div>
              <h2>{drill}</h2>
              <p>开启手机摄像头，为每一遍的重点动作评分。原成绩不变。</p>
              <button
                className="primary"
                onClick={() => {
                  setChecking(true)
                  link.current?.send({ action: 'check-on' })
                }}
              >
                <Camera /> 单拍评分
              </button>
            </>
          )}
          {live && (
            <>
              {action === 'ready' && (hold || autoplay) && (
                <div className="break-note">
                  <b>
                    {hold ? '连播已暂停' : seconds ? seconds + ' 秒后开始' : '站入画面后开始倒计时'}
                  </b>
                  <span>举双手开始 · 交叉暂停 · 摆手换歌</span>
                </div>
              )}
              {action === 'ready' && (
                <PlaySettings
                  mode={mode}
                  detected={cam.status ? undefined : confirmedCount(players, duo)}
                  scoring={scoring}
                  onMode={(mode) => link.current?.send({ action: 'settings', mode })}
                  onScoring={(scoring) => link.current?.send({ action: 'settings', scoring })}
                />
              )}
              {!cam.status &&
                (duo && (playing || action === 'paused') ? (
                  <div className="pair-totals">
                    <span className="p1">P1 {points[0]}</span>
                    <span className="p2">P2 {points[1]}</span>
                  </div>
                ) : (
                  <Signal players={players} duo={duo} />
                ))}
              <p className="feedback" role="status">
                {cam.status ||
                  cameraHint(players, displayMode) ||
                  (ready || action === 'setup'
                    ? startPrompt(players, displayMode, scoring)
                    : checking
                      ? '重点动作 · ' + drill
                      : playing
                        ? '全身已入镜，请看大屏跟跳。'
                        : '大屏已暂停。')}
              </p>
              <div className="phone-actions">
                {!playing && <CameraPicker cam={cam} onSwitch={() => setSharing(false)} />}
                {checking && (
                  <button
                    className="primary"
                    onClick={() => {
                      setChecking(false)
                      link.current?.send({ action: 'check-off' })
                    }}
                  >
                    停止评分
                  </button>
                )}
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
          {live && (
            <p className="note">
              {!canPreview
                ? '动作在手机上识别，请保持此页面亮屏。'
                : !sharing
                  ? '镜像仅手机可见，请保持此页面亮屏。'
                  : hidden
                    ? '大屏已隐藏小窗，画面传输已暂停。'
                    : checking
                      ? '已共享镜像，停止评分时自动关闭。'
                      : '正在共享镜像，曲间休息时暂停传输。'}
            </p>
          )}
          <div className="phone-footer">
            {!moving && (
              <span
                onClickCapture={() => {
                  if (breaks) link.current?.send({ action: 'hold' })
                }}
              >
                <Diagnostics />
              </span>
            )}
            {done && !connection && !drill && (
              <button className="text" onClick={() => link.current?.send({ action: 'practice' })}>
                分段练习
              </button>
            )}
            {drill && !connection ? (
              <button className="text" onClick={() => link.current?.send({ action: 'drill-end' })}>
                <Check /> 结束练习
              </button>
            ) : (
              <button className="text" onClick={stop}>
                <Check /> 结束连接
              </button>
            )}
          </div>
        </section>
      </div>
    </main>
  )
}
