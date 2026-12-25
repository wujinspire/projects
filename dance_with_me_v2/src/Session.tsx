import {
  ArrowLeft,
  Camera,
  ChevronRight,
  CirclePlay,
  MonitorSmartphone,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Trophy,
  X,
} from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { chart, danceAt, target } from './dance'
import type { Track } from './dance'
import { best, clock, music, playMusic, songs, stage } from './catalog'
import { captureTime, empty, guidance, handsUp, Judge } from './score'
import type { Frame } from './score'
import { Review } from './Review'
import { IconPose, Parts, Stage } from './Stage'
import {
  CameraPicker,
  CameraView,
  Code,
  PhoneMirror,
  Signal,
  useCamera,
  usePair,
  useStayAwake,
} from './vision'

type Mode = 'choose' | 'local' | 'phone' | 'practice' | 'demo'
type State = 'setup' | 'playing' | 'paused' | 'result'
type Props = {
  initial: 'choose' | 'phone'
  track: Track
  nextTrack?: Track
  select: (track: Track) => void
  exit: () => void
}

const startGesture = { name: '举手开场', pose: target('raise') }

export function Session({ initial, track, nextTrack, select, exit }: Props) {
  const [mode, change] = useState<Mode>(initial)
  const [state, setState] = useState<State>('setup')
  const [reading, setFrame] = useState<Frame | null>(null)
  const [showSelf, setShowSelf] = useState(true)
  const [phoneHint, setPhoneHint] = useState('')
  const [displayDelay, setDisplayDelay] = useState(0)
  const frame = reading ?? empty
  const [time, setTime] = useState(0)
  const [error, setError] = useState('')
  const [record, setRecord] = useState(false)
  const cues = useMemo(() => chart(track), [track])
  const [judge, reset] = useState(() => new Judge(cues))
  const audio = useRef<HTMLAudioElement>(null)
  const last = useRef(0)
  const lastSample = useRef(0)
  const raisedAt = useRef(0)
  const [holding, setHolding] = useState(0)
  useStayAwake()
  const practice = mode === 'practice'
  const demo = mode === 'demo'
  const remote = mode === 'phone'
  const recovering = state === 'setup' && time > 0
  const firstMove = recovering ? (cues[judge.hits.length] ?? cues[cues.length - 1]) : cues[0]

  function capture(frame: Frame, latency: number) {
    const now = performance.now()
    if (state === 'result' || (state === 'playing' && latency >= 500)) return
    if (phoneHint) setPhoneHint('')
    if (state === 'setup' && handsUp(frame.body)) {
      if (!raisedAt.current || now - last.current > 400) raisedAt.current = now
      const held = now - raisedAt.current
      setHolding(held)
      if (held >= 1000) {
        raisedAt.current = 0
        setHolding(0)
        start(mode, recovering)
      }
    } else if (raisedAt.current) {
      raisedAt.current = 0
      setHolding(0)
    }
    last.current = now
    setFrame(frame)
    if (state === 'playing' && audio.current!.readyState >= 3) {
      const sampleTime = captureTime(audio.current!, latency)
      if (sampleTime < lastSample.current) return
      lastSample.current = sampleTime
      judge.sample(sampleTime, frame.body, displayDelay)
    }
  }
  const local = mode === 'local' || (practice && showSelf)
  const cam = useCamera(local && state !== 'result', practice ? undefined : capture)
  const phone = usePair(remote, capture, ({ action, song }) => {
    if (action === 'preview-on') setShowSelf(true)
    if (action === 'start' && state === 'setup' && ready) start(mode, recovering)
    if (action === 'pause' && state === 'playing') pause()
    if (action === 'camera-lost' || action === 'camera-loading') {
      setPhoneHint(
        action === 'camera-lost' ? '请在手机上检查摄像头或重试' : '手机正在启动动作识别…',
      )
      if (state === 'playing') interrupt()
      else setFrame(null)
    }
    if (action === 'resume' && state === 'paused' && ready) start(mode, true)
    if (action === 'next' && state === 'result' && nextTrack) prepare(nextTrack)
    if (action === 'practice' && state === 'result') phone.practice.current?.()
    if (action === 'select' && state === 'result') {
      const choice = songs.find((track) => track.id === song)
      if (choice) prepare(choice)
    }
  })
  const status = remote ? phone.status : cam.status
  const ready = !status && reading !== null
  const showPreview = state === 'setup' || (showSelf && state !== 'result')
  const localPreview = local && showPreview && (cam.streaming || (practice && state === 'playing'))
  const shared = remote && !status && phone.preview !== null
  const phonePreview = shared && showPreview
  const mirror = localPreview || phonePreview
  const inset = mirror && state === 'playing'
  const canToggle = mode === 'local' || practice || shared
  const hint = guidance(frame.body, frame.face)

  useEffect(() => {
    if (!remote || state !== 'setup' || !ready) return
    phone.peer.current?.send({ action: recovering ? 'resume-ready' : 'ready' })
  }, [remote, state, ready, recovering, phone.peer])

  function toggleMirror() {
    if (remote) phone.peer.current?.send({ action: showSelf ? 'mirror-hide' : 'mirror-show' })
    setShowSelf(!showSelf)
  }

  function prepare(song: Track) {
    if (practice || demo) {
      change('choose')
      setShowSelf(true)
    }
    select(song)
    setTime(0)
    setFrame(null)
    setState('setup')
    setError('')
    if (remote) {
      setPhoneHint('')
      if (phone.status) phone.refresh()
      else phone.peer.current?.send({ action: 'setup' })
    }
  }

  function start(next: Mode, resume = false) {
    const player = audio.current!
    player.volume = track.volume
    last.current = performance.now()
    if (!resume) {
      player.currentTime = 0
      reset(new Judge(cues))
      setTime(0)
      setRecord(false)
    }
    lastSample.current = player.currentTime
    setError('')
    if (next === 'practice' && (mode !== 'practice' || state === 'result')) {
      setShowSelf(mode === 'local' && cam.streaming)
    }
    change(next)
    setState('playing')
    phone.peer.current?.send({ action: 'playing' })
    play(!!error)
  }

  function play(retry: boolean) {
    playMusic(audio.current!, retry).catch((e) => {
      if (e.name === 'AbortError') return
      phone.peer.current?.send({ action: 'paused' })
      setError(
        e.name === 'NotAllowedError'
          ? '浏览器需要一次点击才能播放音乐，请点「继续」。'
          : '音乐未能播放，请检查网络后重试。',
      )
      setState('paused')
    })
  }

  function pause() {
    const player = audio.current!
    player.pause()
    setTime(player.currentTime)
    phone.peer.current?.send({ action: 'paused' })
    setState('paused')
  }

  function seek(seconds: number) {
    audio.current!.currentTime = seconds
    setTime(seconds)
  }

  function musicFailed() {
    pause()
    setError('音乐加载中断，请检查网络后点「继续」重试。')
  }

  function interrupt() {
    audio.current!.currentTime = lastSample.current
    setFrame(null)
    pause()
  }

  function reconnect() {
    setPhoneHint('')
    setState('setup')
    setFrame(null)
    setError('')
    if (remote) phone.refresh()
    else cam.retry()
  }

  function back() {
    if (state === 'setup' && mode !== 'choose') {
      change('choose')
      setFrame(null)
      setError('')
    } else exit()
  }

  function finish() {
    if (practice) audio.current!.playbackRate = 1
    else judge.advance(Infinity)
    phone.peer.current?.send({
      action: 'done',
      score: judge.score,
      song: track.id,
      next: nextTrack?.id,
    })
    if (!demo && !practice && judge.score > best(track)) {
      localStorage.setItem('best-' + track.id, String(judge.score))
      setRecord(true)
    }
    setState('result')
  }

  useEffect(() => {
    if (state !== 'playing') return
    const player = audio.current!
    let handle = 0
    let prior = -1
    let progressed = performance.now()
    let retried = false
    function update() {
      handle = requestAnimationFrame(update)
      const t = player.currentTime
      if (Math.abs(t - prior) < 0.025) {
        const idle = performance.now() - progressed
        if (!retried && t === 0 && !player.readyState && !player.paused && idle > 4000) {
          retried = true
          progressed = performance.now()
          play(true)
        } else if (!player.ended && idle > 8000) musicFailed()
        return
      }
      progressed = performance.now()
      prior = t
      setTime(t)
      if (demo) {
        const beat = ((t - 0.09 - track.offset) * track.bpm) / 60
        const index = cues.findIndex((c) => c.beat > beat)
        judge.sample(t, danceAt(cues, index < 0 ? cues.length : index, beat))
      } else if (!practice && performance.now() - last.current > 1500) interrupt()
    }
    update()
    return () => cancelAnimationFrame(handle)
  }, [state, track, cues, judge, demo, practice])

  useEffect(() => {
    if (!practice && !demo && status) {
      if (remote) setPhoneHint('')
      if (state === 'playing') interrupt()
      else setFrame(null)
    }
    const key = (e: KeyboardEvent) => {
      if (document.querySelector('dialog[open]')) return
      if (e.key === 'Escape') state === 'playing' ? pause() : back()
      if (e.code !== 'Space' || e.repeat || e.target instanceof HTMLButtonElement) return
      if (state === 'playing') pause()
      else if (state === 'paused' && (demo || practice || ready)) start(mode, true)
    }
    const hide = () => {
      if (document.hidden && state === 'playing') pause()
    }
    window.addEventListener('keydown', key)
    document.addEventListener('visibilitychange', hide)
    return () => {
      window.removeEventListener('keydown', key)
      document.removeEventListener('visibilitychange', hide)
    }
  }, [state, mode, status, ready, track])

  return (
    <main
      className={
        'game center ' + state + (inset ? ' with-mirror' : '') + (practice ? ' training' : '')
      }
      style={{ backgroundImage: 'url(' + stage(track) + ')' }}
    >
      <audio
        ref={audio}
        preload="auto"
        src={music(track)}
        onError={state === 'playing' ? musicFailed : undefined}
        onEnded={state === 'playing' ? finish : undefined}
      />
      <div className={inset ? 'self-view' : mirror ? 'sheet mirror-layout' : 'camera-root'}>
        <CameraView cam={cam} visible={localPreview} />
        {phonePreview && <PhoneMirror preview={phone.preview} />}
        {state === 'setup' && (
          <section
            className={
              'setup-panel' + (mirror ? '' : ' sheet') + (mode === 'choose' ? '' : ' calibration')
            }
          >
            <button className="circle close" onClick={back} aria-label="返回">
              {mode === 'choose' ? <X /> : <ArrowLeft />}
            </button>
            <div className="kicker">
              <Sparkles />
              {track.genre} · {clock(track.duration)}
            </div>
            <h2>{track.title}</h2>
            {recovering && (
              <p>
                已保留 {judge.score} 分 · 从 {clock(time)} 继续
              </p>
            )}
            {mode === 'choose' ? (
              <>
                <p>跟着领舞做镜像动作。屏幕左侧的手抬起时，你也抬左手。</p>
                <button className="option" onClick={() => change('local')}>
                  <Camera />
                  <span>
                    本机摄像头<small>全身入镜，实时评分</small>
                  </span>
                  <ChevronRight />
                </button>
                <button className="option" onClick={() => change('phone')}>
                  <MonitorSmartphone />
                  <span>
                    手机配对<small>大屏播放，手机识别动作</small>
                  </span>
                  <ChevronRight />
                </button>
                <div className="twins">
                  <button className="secondary" onClick={() => start('practice')}>
                    <Play />
                    自由练习
                  </button>
                  <button className="secondary" onClick={() => start('demo')}>
                    <CirclePlay />
                    模拟跟跳
                  </button>
                </div>
                <p className="note">练习和模拟无需摄像头，不记录成绩。</p>
              </>
            ) : (
              <>
                {remote && status && (
                  <>
                    <p>手机和大屏连同一 Wi-Fi，扫码后开启前置摄像头。</p>
                    <Code room={phone.room} />
                  </>
                )}
                {ready && <Signal frame={frame} />}
                <p className="feedback" role="status">
                  {status ||
                    (!reading &&
                      (remote ? phoneHint || '请在手机上开启摄像头' : '正在识别动作…')) ||
                    hint ||
                    (holding
                      ? '保持举手 · ' + Math.floor(holding / 10) + '%'
                      : '双手举高 1 秒，自动开跳')}
                </p>
                {ready && (
                  <div className={hint ? 'tutorial' : 'tutorial with-gesture'}>
                    {!hint && (
                      <>
                        <div
                          className="gesture"
                          style={{
                            background:
                              'conic-gradient(var(--mint) ' +
                              holding * 0.36 +
                              'deg, #65fae74d 0deg)',
                          }}
                        >
                          <IconPose cue={startGesture} />
                        </div>
                        <ChevronRight />
                      </>
                    )}
                    <IconPose cue={firstMove} active />
                    <span>
                      {recovering ? '下一拍' : '第一拍'} · {firstMove.name}
                      <small>{hint ? '可先开始，入镜后自动计分' : '圆环收拢时摆到位'}</small>
                    </span>
                  </div>
                )}
                {status ? (
                  <button className="secondary" onClick={remote ? phone.refresh : cam.retry}>
                    <RefreshCw />
                    {remote ? '刷新二维码' : '重新连接'}
                  </button>
                ) : (
                  <button
                    className="primary"
                    disabled={!ready}
                    onClick={() => start(mode, recovering)}
                  >
                    <Play fill="currentColor" />
                    {recovering ? '继续跟跳' : '开始跟跳'}
                  </button>
                )}
                <p className="note">
                  <ShieldCheck />
                  {phonePreview
                    ? '开跳后画面缩为小窗，可随时隐藏'
                    : remote && ready
                      ? '在手机上点「开启大屏预览」可查看自己'
                      : '视频不上传，人脸只提示朝向。'}
                </p>
                <div className="setup-actions">
                  {!remote && <CameraPicker cam={cam} />}
                  <button className="text" onClick={() => start('practice')}>
                    先自由练习
                  </button>
                </div>
              </>
            )}
          </section>
        )}
        {state === 'paused' && (
          <section className={mirror ? 'setup-panel' : 'sheet'}>
            <div className="kicker">
              {clock(time)} / {clock(track.duration)}
            </div>
            <h2>已暂停</h2>
            {error && <p role="alert">{error}</p>}
            {!practice && !demo && ready && (
              <details className="delay">
                <summary>投屏延迟补偿 · {displayDelay} ms</summary>
                <p>跟着电视跳却总被判晚时，逐步调高。只影响接下来的评分。</p>
                <input
                  type="range"
                  aria-label="投屏延迟补偿"
                  aria-valuetext={displayDelay + ' 毫秒'}
                  min={0}
                  max={300}
                  step={25}
                  value={displayDelay}
                  onChange={(e) => setDisplayDelay(+e.target.value)}
                />
              </details>
            )}
            {!practice && !demo && !ready ? (
              <>
                <p role="status">{status || phoneHint || '摄像头信号中断，正在等待画面恢复'}</p>
                <p>已保留 {judge.score} 分 · 重连后可以从这里继续</p>
                <button className="primary" onClick={reconnect}>
                  重新连接
                </button>
              </>
            ) : (
              <div className="twins">
                <button className="primary" onClick={() => start(mode, true)}>
                  <Play />
                  继续
                </button>
                <button className="secondary" onClick={() => start(mode)}>
                  <RotateCcw />
                  重来
                </button>
              </div>
            )}
            <div className="setup-actions">
              {local && <CameraPicker cam={cam} />}
              <button className="text" onClick={exit}>
                返回曲库
              </button>
            </div>
          </section>
        )}
      </div>
      {state === 'playing' && (
        <Stage
          {...{ track, judge, time, frame, practice, demo, pause }}
          audio={audio.current!}
          seek={practice ? seek : undefined}
          mirror={canToggle ? { visible: showSelf, toggle: toggleMirror } : undefined}
        />
      )}
      {state === 'result' && (
        <section className="sheet results">
          <div className="kicker">
            <Trophy />
            {demo
              ? '模拟成绩 · 不记纪录'
              : practice
                ? '练习完成'
                : record
                  ? '新的个人最佳！'
                  : '本次成绩'}
          </div>
          <h2>{track.title}</h2>
          {!practice && (
            <>
              <div className="final-score">
                {judge.score}
                <small> / 10,000</small>
              </div>
              <div className="summary">
                <span>
                  完美动作{' '}
                  <b>
                    {judge.hits.filter((hit) => hit.grade === 'PERFECT').length}/{cues.length}
                  </b>
                </span>
                <span>
                  最长连击 <b>{judge.longest}</b>
                </span>
              </div>
              <p className="note">动作匹配度 · 节拍与动作变化另计</p>
              <Parts
                values={Array.from(
                  { length: 5 },
                  (_, i) =>
                    judge.hits.reduce((total, hit) => total + hit.parts[i], 0) / cues.length,
                )}
              />
            </>
          )}
          <div className="twins">
            <button
              className="primary"
              onClick={() => {
                if (demo || practice) start(mode)
                else prepare(track)
              }}
            >
              <RotateCcw />
              再跳一次
            </button>
            <button className="secondary" onClick={exit}>
              返回曲库
            </button>
          </div>
          <div className="after-song">
            {!practice && (
              <Review
                {...{ judge, demo, track, displayDelay }}
                audio={audio.current!}
                phone={remote ? phone : undefined}
              />
            )}
            {nextTrack && (
              <button className="text" onClick={() => prepare(nextTrack)}>
                下一首 · {nextTrack.title} <ChevronRight />
              </button>
            )}
          </div>
        </section>
      )}
    </main>
  )
}
