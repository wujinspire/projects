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
import { useEffect, useEffectEvent, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { best, bestKey, clock, music, playMusic, songs, stage } from './catalog'
import { demoPair } from './coach'
import { chart, danceAt, target } from './dance'
import type { Track } from './dance'
import { Diagnostics, logEvent, logRound } from './Diagnostics'
import { AutoDuo, cameraHint, confirmedCount, Partners, startPrompt } from './duo'
import { BreakGestures, Countdown, crossed, restLabel, restSeconds } from './gestures'
import { autoplayPaused, autoplayToggle, gestureHelp, startingIn, stepIn, t } from './i18n'
import { Logo } from './Logo'
import { portraitNotice, RoundPortraits } from './portraits'
import { Review } from './Review'
import { captureTime, handsUp, Judge, nobody, scoringNames, signalTimeoutMs, solo } from './score'
import type { PlayerMode, Players, Scoring } from './score'
import { IconPose, Parts, Stage, useAvatar } from './Stage'
import {
  CameraPicker,
  CameraView,
  Code,
  PhoneMirror,
  Portrait,
  PlaySettings,
  Signal,
  useCamera,
  usePair,
  useStayAwake,
  useTracker,
} from './vision'

type Mode = 'choose' | 'local' | 'phone' | 'practice' | 'demo'
type State = 'setup' | 'playing' | 'paused' | 'result'
type Props = {
  initial: 'choose' | 'phone'
  track: Track
  nextTrack?: Track
  select: (track: Track) => void
  exit: () => void
  autoplay: boolean
  onAutoplay: (value: boolean) => void
}

const startGesture = { name: t('Hands up', '举手开场'), pose: target('raise') }
const maxStartLagMs = 500

function simulate(judge: Judge, time: number, beat: number) {
  const index = judge.cues.findIndex((c) => c.beat > beat)
  const pose = danceAt(judge.cues, index < 0 ? judge.cues.length : index, beat)
  judge.sample(time, pose)
  return pose
}

export function Session({ initial, track, nextTrack, select, exit, autoplay, onAutoplay }: Props) {
  const [mode, change] = useState<Mode>(initial)
  const [state, setState] = useState<State>('setup')
  const controls = useTracker(() => new BreakGestures())
  const countdown = useTracker(() => new Countdown(6))
  const [hold, setHold] = useState(false)
  const [present, setPresent] = useState(false)
  const requireRelease = useRef(false)
  const [seconds, setSeconds] = useState(6)
  const [chained, setChained] = useState(false)
  const [rest, setRest] = useState(false)
  const remainingRest = useRef(0)
  const restFrame = useRef<{ pair: Players; time: number } | null>(null)
  const [reading, setFrame] = useState<Players | null>(null)
  const [playerMode, setPlayerMode] = useState<PlayerMode>('auto')
  const [scoring, setScoring] = useState<Scoring>('relaxed')
  const [selected, setSelected] = useState(0)
  const partners = useTracker(() => new Partners())
  const portraits = useTracker(() => new RoundPortraits())
  const [photos, setPhotos] = useState<string[]>([])
  const [privatePhoto, setPrivatePhoto] = useState(false)
  const attendance = useTracker(() => new AutoDuo())
  const [autoDuo, setAutoDuo] = useState(false)
  const [showSelf, setShowSelf] = useState(true)
  const [phoneHint, setPhoneHint] = useState('')
  const [displayDelay, setDisplayDelay] = useState(0)
  const players = reading ?? nobody
  const [time, setTime] = useState(0)
  const [buffering, setBuffering] = useState(false)
  const [error, setError] = useState('')
  const [record, setRecord] = useState(false)
  const cues = useMemo(() => chart(track), [track])
  const [[judge, partner], reset] = useState<[Judge, Judge?]>(() => [new Judge(cues)])
  const audio = useRef<HTMLAudioElement>(null)
  const demoCanvas = useRef<HTMLCanvasElement>(null)
  const last = useRef(0)
  const lastSample = useRef(0)
  const raisedAt = useRef(0)
  const lastRaised = useRef(0)
  const [holding, setHolding] = useState(0)
  useStayAwake()
  const practice = mode === 'practice'
  const demo = mode === 'demo'
  const remote = mode === 'phone'
  const recovering = state === 'setup' && time > 0
  const configuring = state === 'setup' && !recovering
  const resting = state === 'result' && rest
  const model = useAvatar(state !== 'result' ? track.stage : resting ? nextTrack?.stage : undefined)
  const waiting = configuring || resting
  const counting = autoplay && (resting || (configuring && (remote || chained))) && !hold
  const scanMode = waiting ? playerMode : partner ? 'duo' : 'solo'
  const duo = scanMode === 'duo' || (scanMode === 'auto' && autoDuo)
  const displayMode = duo ? 'duo' : scanMode
  const frame = duo ? players[0] : solo(players)
  const result = selected && partner ? partner : judge
  const photoNote = portraitNotice(photos, privatePhoto)
  const saved = partner
    ? 'P1 ' + judge.score + ' · P2 ' + partner.score
    : judge.score + t(' pts', ' 分')
  const firstMove = recovering ? (cues[judge.hits.length] ?? cues[cues.length - 1]) : cues[0]

  function capture(pair: Players, latency: number) {
    const now = performance.now()
    if (state === 'result' && !resting) return
    if (!Number.isFinite(latency) || latency < 0 || latency >= signalTimeoutMs) return
    if (phoneHint) setPhoneHint('')
    if (mode === 'local' && (configuring || state === 'playing'))
      portraits.current.observe(pair, duo, now)
    // Let a slow camera preview and start manually without acting on a stale gesture.
    if (state !== 'playing' && latency >= maxStartLagMs) {
      if (!resting) setFrame(pair)
      return
    }
    const confirming = scanMode === 'auto' && !duo && pair.every((p) => p.body)
    if (scanMode === 'auto') {
      const confirmed = attendance.current.observe(pair, now)
      if (confirmed !== autoDuo) {
        setAutoDuo(confirmed)
        logEvent(
          confirmed
            ? t('Auto · Two dancers confirmed', '自动 · 左右两人持续入镜，确认双人')
            : t('Auto · Second dancer lost, back to solo', '自动 · 未持续检出两人，回到单人'),
        )
      }
    }
    const dancers = duo ? pair : [solo(pair)]
    const blocked = document.hidden || !!document.querySelector('dialog[open]')
    const gesture = waiting && !blocked ? controls.current.observe(pair, duo, now) : null
    if (gesture === 'hold') {
      logEvent(track.title + t(' · Wrists crossed, autoplay paused', ' · 交叉手势暂停连播'))
      setHold(true)
      setHolding(0)
      raisedAt.current = 0
      return
    }
    if (gesture === 'next' && nextTrack) {
      logEvent(track.title + t(' · Waved to skip to ', ' · 挥手切换到 ') + nextTrack.title)
      prepare(nextTrack, true)
      return
    }
    if (counting && configuring && !blocked) {
      const allVisible = !confirming && dancers.every((p) => p.body && !crossed(p.body))
      setPresent(allVisible)
      const remaining = countdown.current.observe(allVisible, now)
      setSeconds(remaining)
      if (!remaining) {
        start(mode, false, pair)
        return
      }
    }
    const relaxedPair = duo && scoring === 'relaxed'
    const raised = dancers.map((p) => handsUp(p.body, scoring === 'relaxed'))
    if (waiting && dancers.every((p, i) => p.body && !raised[i])) requireRelease.current = false
    const partial = relaxedPair && dancers.every((p, i) => !p.body || raised[i])
    if (
      (state === 'setup' || resting) &&
      !confirming &&
      !blocked &&
      !requireRelease.current &&
      raised.every(Boolean) &&
      (!resting || now - lastFinished.current > 1800)
    ) {
      if (!raisedAt.current || now - lastRaised.current > (relaxedPair ? 450 : 350))
        raisedAt.current = now
      lastRaised.current = now
      const held = now - raisedAt.current
      setHolding(held)
      if (held >= 1000) {
        raisedAt.current = 0
        setHolding(0)
        if (resting && nextTrack) prepare(nextTrack, true)
        else start(mode, recovering, pair)
        return
      }
    } else if (raisedAt.current && (!duo || now - lastRaised.current > (partial ? 450 : 180))) {
      raisedAt.current = 0
      setHolding(0)
    }
    last.current = now
    if (resting) {
      restFrame.current = { pair, time: now - latency }
      return
    }
    const positioned = duo && !configuring ? partners.current.place(pair, now) : pair
    setFrame(positioned)
    if (state === 'playing' && audio.current!.readyState >= 3) {
      const sampleTime = captureTime(audio.current!, latency)
      if (sampleTime < lastSample.current) return
      lastSample.current = sampleTime
      const count = judge.hits.length
      judge.sample(sampleTime, (partner ? positioned[0] : solo(pair)).body, displayDelay)
      partner?.sample(sampleTime, positioned[1].body, displayDelay)
      if (remote && partner && count !== judge.hits.length) {
        phone.peer.current?.send({ action: 'scores', score: judge.score, second: partner.score })
      }
    }
  }
  const lastFinished = useRef(0)
  const local = mode === 'local' || (practice && showSelf)
  const cam = useCamera(
    local && (state !== 'result' || resting),
    practice ? undefined : capture,
    scanMode,
    mode === 'local' && (configuring || state === 'playing'),
  )
  const phone = usePair(
    remote,
    capture,
    ({ action, song, mode: choice, scoring: rule, photos: images }) => {
      if (
        action === 'portraits' &&
        state === 'result' &&
        song === track.id &&
        Array.isArray(images)
      ) {
        setPrivatePhoto(images.length === 0)
        setPhotos(images.slice(0, partner ? 2 : 1))
      }
      if (action === 'hold' && waiting) setHold(true)
      if (action === 'unhold' && waiting) setHold(false)
      if (action === 'rest-stop' && resting) stopRest()
      if (action === 'settings' && configuring) {
        if (choice === 'auto' || choice === 'solo' || choice === 'duo') chooseMode(choice)
        if (rule === 'relaxed' || rule === 'strict') setScoring(rule)
      }
      if (action === 'preview-on') setShowSelf(true)
      if (action === 'start' && state === 'setup' && ready) start(mode, recovering)
      if (action === 'pause' && state === 'playing') pause()
      if (action === 'camera-lost' || action === 'camera-loading') {
        restFrame.current = null
        setPhoneHint(
          action === 'camera-lost'
            ? t('Check the camera on your phone and try again', '请在手机上检查摄像头或重试')
            : t('Starting motion tracking on your phone…', '手机正在启动动作识别…'),
        )
        if (state === 'playing') interrupt()
        else setFrame(null)
      }
      if (action === 'resume' && state === 'paused' && ready) start(mode, true)
      if (action === 'next' && waiting && nextTrack) prepare(nextTrack, true)
      if (action === 'next' && state === 'result' && !resting && nextTrack) prepare(nextTrack)
      if (action === 'practice' && state === 'result') {
        stopRest()
        phone.practice.current?.()
      }
      if (action === 'select' && state === 'result') {
        const choice = songs.find((track) => track.id === song)
        if (choice) prepare(choice)
      }
    },
  )
  const status = remote ? phone.status : cam.status
  const ready = !status && reading !== null
  const continuing = configuring && chained && counting && !seconds && !status && !phoneHint
  const showPreview = !continuing && (state === 'setup' || (showSelf && state !== 'result'))
  const localPreview = local && showPreview && (cam.streaming || (practice && state === 'playing'))
  const shared = remote && !status && phone.preview !== null
  const phonePreview = shared && showPreview
  const duoDemo = demo && !!partner
  const demoPreview = duoDemo && showSelf && state === 'playing'
  const mirror = localPreview || phonePreview || demoPreview
  const inset = mirror && state === 'playing'
  const canToggle = mode === 'local' || practice || shared || duoDemo
  const hint = holding ? '' : cameraHint(players, displayMode)

  useEffect(() => {
    attendance.current = new AutoDuo()
    setAutoDuo(false)
  }, [mode, scanMode, waiting, status, phoneHint])

  useEffect(() => {
    raisedAt.current = 0
    setHolding(0)
  }, [mode, scanMode, duo, scoring, state])

  useEffect(() => {
    if (remote && !phone.status) {
      phone.peer.current?.send({ action: 'settings', mode: scanMode, autoDuo, scoring })
    }
  }, [remote, phone.status, phone.peer, scanMode, autoDuo, scoring])

  useEffect(() => {
    if (!remote || state !== 'setup' || !ready) return
    phone.peer.current?.send({ action: recovering ? 'resume-ready' : 'ready' })
  }, [remote, state, ready, recovering, phone.peer])

  useEffect(() => {
    if (!waiting || !remote || phone.status) return
    phone.peer.current?.send({
      action: 'countdown',
      seconds: resting || (counting && present) ? seconds : undefined,
      hold,
      rest: resting,
      next: nextTrack?.id,
      autoplay: counting,
    })
  }, [
    remote,
    phone.status,
    phone.peer,
    seconds,
    counting,
    hold,
    resting,
    waiting,
    nextTrack,
    present,
  ])

  useEffect(() => {
    if (!resting) return
    const idle = setTimeout(stopRest, 120000)
    return () => clearTimeout(idle)
  }, [resting])

  const advancePlaylist = useEffectEvent(() => {
    if (resting && counting && nextTrack) prepare(nextTrack, true, 0)
  })

  // Start with the new audio source before the next paint if the camera is current.
  useLayoutEffect(() => {
    const frame = restFrame.current
    if (continuing && frame && performance.now() - frame.time < maxStartLagMs)
      start(mode, false, frame.pair)
  }, [continuing])

  useEffect(() => {
    if (!resting || !counting) return
    const end = performance.now() + remainingRest.current
    let timer = 0
    function tick() {
      const ms = end - performance.now()
      if (ms <= 0) return advancePlaylist()
      const left = Math.ceil(ms / 1000)
      setSeconds(left)
      timer = window.setTimeout(tick, ms - (left - 1) * 1000)
    }
    tick()
    return () => {
      clearTimeout(timer)
      remainingRest.current = Math.max(0, end - performance.now())
    }
  }, [resting, counting])

  function stopRest() {
    setRest(false)
    if (remote) phone.peer.current?.send({ action: 'countdown', rest: false })
  }

  function toggleMirror() {
    if (remote) phone.peer.current?.send({ action: showSelf ? 'mirror-hide' : 'mirror-show' })
    setShowSelf(!showSelf)
  }

  function chooseMode(choice: PlayerMode) {
    setPlayerMode(choice)
    logEvent(
      t('Players · ', '人数设置 · ') +
        { auto: t('Auto', '自动'), solo: t('Solo', '单人'), duo: t('Duo', '双人') }[choice],
    )
  }

  function prepare(song: Track, chain = false, delay = chain ? 3 : 6) {
    countdown.current = new Countdown(delay)
    controls.current.reset(performance.now())
    setSeconds(delay)
    setPresent(false)
    setHold(false)
    setRest(false)
    setChained(chain)
    raisedAt.current = 0
    setHolding(0)
    if (delay) {
      setAutoDuo(false)
      attendance.current = new AutoDuo()
    }
    portraits.current = new RoundPortraits()
    setPhotos([])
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
      if (delay) setPhoneHint('')
      if (phone.status) phone.refresh()
      else phone.peer.current?.send({ action: 'setup' })
    }
  }

  function start(next: Mode, resume = false, seen = players) {
    restFrame.current = null
    const player = audio.current!
    player.volume = track.volume
    const now = performance.now()
    const two = resume
      ? !!partner
      : next !== 'practice' &&
        (scanMode === 'duo' || (scanMode === 'auto' && attendance.current.canStart(seen, now)))
    if (!resume) {
      setHold(false)
      setRest(false)
      setChained(false)
      setPrivatePhoto(false)
      setPhotos([])
      player.currentTime = 0
      partners.current = new Partners()
      if (two) partners.current.place(seen, now)
      reset([new Judge(cues, scoring), two ? new Judge(cues, scoring) : undefined])
      setSelected(0)
      setTime(0)
      setRecord(false)
    }
    last.current = now
    lastSample.current = player.currentTime
    setError('')
    if (next === 'practice' && (mode !== 'practice' || state === 'result')) {
      setShowSelf(mode === 'local' && cam.streaming)
    }
    change(next)
    setState('playing')
    const command = {
      action: 'playing',
      song: track.id,
      selection: resume ? undefined : playerMode,
      visible: seen.filter((p) => p.body).length,
      scoring,
      score: resume ? judge.score : 0,
      second: two ? (resume ? partner?.score : 0) : undefined,
    }
    phone.peer.current?.send(command)
    if (next === 'local' || next === 'phone') logRound(command)
    play(!!error)
  }

  function play(retry: boolean) {
    playMusic(audio.current!, retry).catch((e) => {
      if (e.name === 'AbortError') return
      phone.peer.current?.send({ action: 'paused' })
      setError(
        e.name === 'NotAllowedError'
          ? t(
              'Tap Resume to allow music playback.',
              '浏览器需要一次点击才能播放音乐，请点「继续」。',
            )
          : t(
              'Music couldn’t play. Check your connection and try again.',
              '音乐未能播放，请检查网络后重试。',
            ),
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
    setError(
      t(
        'Music stopped loading. Check your connection and tap Resume.',
        '音乐加载中断，请检查网络后点「继续」重试。',
      ),
    )
  }

  function interrupt() {
    const gap = Math.round(performance.now() - last.current)
    const source = remote ? t('Phone', '手机') : t('Local', '本机')
    logEvent(
      `${track.title} · ${clock(lastSample.current)} ` +
        t(
          `Paused · ${source} tracking lost for ${gap} ms`,
          `暂停 · ${source}识别信号中断 ${gap} ms`,
        ),
    )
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
    if (state === 'setup' && mode !== 'choose' && !(remote && status)) {
      portraits.current = new RoundPortraits()
      change('choose')
      setFrame(null)
      setError('')
    } else exit()
  }

  function finish() {
    if (mode === 'local') setPhotos(portraits.current.results(!!partner))
    setFrame(null)
    const continuous = autoplay && !demo && !practice && !!nextTrack
    lastFinished.current = performance.now()
    controls.current.reset(lastFinished.current)
    requireRelease.current = true
    setPresent(false)
    remainingRest.current = restSeconds * 1000
    setSeconds(restSeconds)
    setRest(continuous)
    setHold(false)
    if (practice) audio.current!.playbackRate = 1
    else judge.advance(Infinity)
    partner?.advance(Infinity)
    const captured = (player: Judge) => player.hits.filter((hit) => hit.pose).length
    const command = {
      action: 'done',
      rest: continuous,
      score: judge.score,
      second: partner?.score,
      beats: cues.length,
      captured: partner ? [captured(judge), captured(partner)] : [captured(judge)],
      song: track.id,
      next: nextTrack?.id,
    }
    phone.peer.current?.send(command)
    if (!practice && !demo) logRound(command)
    if (!demo && !practice && !partner && judge.score > best(track, scoring)) {
      localStorage.setItem(bestKey(track, scoring), String(judge.score))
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
    let resuming = player.currentTime > 0 && player.readyState < player.HAVE_FUTURE_DATA
    function update() {
      handle = requestAnimationFrame(update)
      const t = player.currentTime
      if (Math.abs(t - prior) < 0.025) {
        const idle = performance.now() - progressed
        if (!retried && t === 0 && !player.readyState && !player.paused && idle > 4000) {
          retried = true
          progressed = performance.now()
          play(true)
        } else if (!player.ended && idle > (resuming ? 15_000 : 8000)) musicFailed()
        return
      }
      if (prior >= 0) resuming = false
      progressed = performance.now()
      prior = t
      setTime(t)
      if (demo) {
        const beat = ((t - 0.09 - track.offset) * track.bpm) / 60
        const first = simulate(judge, t, beat)
        if (partner) {
          const late = beat - 0.65 - 0.45 * Math.sin((beat * Math.PI) / 16)
          const second = simulate(partner, t, late)
          if (demoCanvas.current) {
            demoPair(demoCanvas.current.getContext('2d')!, first, second, beat)
          }
        }
      } else if (!practice && performance.now() - last.current > signalTimeoutMs) interrupt()
    }
    update()
    return () => cancelAnimationFrame(handle)
  }, [state, track, judge, partner, demo, practice])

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
      if (document.hidden && state === 'playing') {
        if (!practice && !demo)
          logEvent(track.title + t(' · Paused while in the background', ' · 页面切到后台，已暂停'))
        pause()
      }
      if (document.hidden && resting) setHold(true)
    }
    window.addEventListener('keydown', key)
    document.addEventListener('visibilitychange', hide)
    return () => {
      window.removeEventListener('keydown', key)
      document.removeEventListener('visibilitychange', hide)
    }
  }, [state, mode, status, ready, track, resting])

  return (
    <main
      className={
        'game center ' + state + (inset ? ' with-mirror' : '') + (practice ? ' training' : '')
      }
      style={{ backgroundImage: 'url(' + stage(track) + ')' }}
    >
      {state !== 'playing' && <Logo />}
      <audio
        ref={audio}
        preload="auto"
        src={music(track)}
        onWaiting={() => setBuffering(true)}
        onPlaying={() => setBuffering(false)}
        onError={state === 'playing' ? musicFailed : undefined}
        onEnded={state === 'playing' ? finish : undefined}
      />
      <div className={inset ? 'self-view' : mirror ? 'sheet mirror-layout' : 'camera-root'}>
        <CameraView cam={cam} visible={localPreview} />
        {phonePreview && <PhoneMirror preview={phone.preview} />}
        {demoPreview && (
          <canvas
            className="demo-pair"
            width="640"
            height="400"
            ref={demoCanvas}
            aria-label={t('Duo demo moves', '双人模拟动作')}
          />
        )}
        {continuing && (
          <section className={ready ? 'sheet' : undefined} role="status">
            <div className="kicker">
              {t('Up next', '下一首')} · {track.title}
            </div>
            {ready && (
              <>
                <p>
                  {t(
                    'Camera lag detected. Playback will resume when it clears.',
                    '镜头延迟较高，恢复后自动播放。',
                  )}
                </p>
                <div className="twins">
                  <button className="primary" onClick={() => start(mode)}>
                    {t('Start now', '手动开始')}
                  </button>
                  <button className="secondary" onClick={exit}>
                    {t('Back to library', '返回曲库')}
                  </button>
                </div>
              </>
            )}
          </section>
        )}
        {state === 'setup' && !continuing && (
          <section
            className={
              'setup-panel' + (mirror ? '' : ' sheet') + (mode === 'choose' ? '' : ' calibration')
            }
          >
            <button className="circle close" onClick={back} aria-label={t('Back', '返回')}>
              {mode === 'choose' ? <X /> : <ArrowLeft />}
            </button>
            <div className="kicker">
              <Sparkles />
              {track.genre} · {clock(track.duration)}
            </div>
            <h2>{track.title}</h2>
            {recovering && (
              <p>
                {t(
                  `${saved} saved · Resume at ${clock(time)}`,
                  `已保留 ${saved} · 从 ${clock(time)} 继续`,
                )}
              </p>
            )}
            {configuring && (
              <PlaySettings
                mode={playerMode}
                detected={ready ? confirmedCount(players, duo) : undefined}
                scoring={scoring}
                onMode={chooseMode}
                onScoring={setScoring}
              />
            )}
            {configuring && (
              <label className="face-choice autoplay-choice">
                <input
                  type="checkbox"
                  checked={autoplay}
                  onChange={(e) => {
                    onAutoplay(e.target.checked)
                    setHold(false)
                  }}
                />
                {t('Autoplay', '自动连播')}
              </label>
            )}
            {mode === 'choose' || (remote && status && configuring) ? (
              <>
                {remote && (
                  <div className="pair-first">
                    <Code room={phone.room} />
                    <div>
                      <strong>{t('Scan to pair', '手机扫码')}</strong>
                      <p>
                        {t(
                          'Place your phone by the screen, camera facing you.',
                          '手机放在屏幕旁，镜头对准你。',
                        )}
                        {duo && t(' Stand side by side.', '两人左右分站。')}
                      </p>
                      <small role="status">{status}</small>
                      <button className="text" onClick={phone.refresh}>
                        <RefreshCw />
                        {t('New code', '刷新二维码')}
                      </button>
                    </div>
                  </div>
                )}
                {!remote && (
                  <p>
                    {duo
                      ? t(
                          'Share one camera. P1 on the left and P2 on the right. Each dancer gets a score.',
                          '共用一个镜头，P1 站左侧，P2 站右侧。两人各自计分。',
                        )
                      : playerMode === 'auto'
                        ? t(
                            'Auto detects one or two dancers. Stand side by side for separate scores.',
                            '自动识别 1–2 人。双人左右分站，各自计分。',
                          )
                        : t(
                            'Mirror the coach. When the hand on the left goes up, raise your left hand.',
                            '跟着领舞做镜像动作。屏幕左侧的手抬起时，你也抬左手。',
                          )}
                  </p>
                )}
                <button className="option" onClick={() => change('local')}>
                  <Camera />
                  <span>
                    {t('Use this camera', '本机摄像头')}
                    <small>
                      {duo
                        ? t('One camera, two scores', '双人同屏，独立评分')
                        : t('Full-body tracking and live scores', '全身入镜，实时评分')}
                    </small>
                  </span>
                  <ChevronRight />
                </button>
                {!remote && (
                  <button className="option" onClick={() => change('phone')}>
                    <MonitorSmartphone />
                    <span>
                      {t('Pair phone', '手机配对')}
                      <small>
                        {t('Watch the screen. Your phone tracks you.', '大屏播放，手机识别动作')}
                      </small>
                    </span>
                    <ChevronRight />
                  </button>
                )}
                <div className="twins">
                  <button className="secondary" onClick={() => start('practice')}>
                    <Play />
                    {t('Practice', '自由练习')}
                  </button>
                  <button className="secondary" onClick={() => start('demo')}>
                    <CirclePlay />
                    {duo ? t('Duo demo', '双人模拟') : t('Demo', '模拟跟跳')}
                  </button>
                </div>
                <p className="note">
                  {duo
                    ? t(
                        'P2 is sometimes a beat late in the demo. No camera needed.',
                        '双人模拟中 P2 偶尔慢一拍，无需摄像头。',
                      )
                    : t(
                        'Practice and demo need no camera. Scores aren’t saved.',
                        '练习和模拟无需摄像头，不记录成绩。',
                      )}
                </p>
              </>
            ) : (
              <>
                {remote && status && (
                  <>
                    <p>
                      {t(
                        'Join the same Wi-Fi, scan the code and turn on the front camera.',
                        '手机和大屏连同一 Wi-Fi，扫码后开启前置摄像头。',
                      )}
                      {duo && t(' Turn your phone sideways.', '建议横放手机。')}
                    </p>
                    <Code room={phone.room} />
                  </>
                )}
                {ready && <Signal players={players} duo={duo} />}
                <p className="feedback" role="status">
                  {status ||
                    (!reading &&
                      (remote
                        ? phoneHint || t('Turn on the camera on your phone', '请在手机上开启摄像头')
                        : t('Looking for movement…', '正在识别动作…'))) ||
                    hint ||
                    (holding
                      ? t('Keep hands up · ', '保持举手 · ') + Math.floor(holding / 10) + '%'
                      : startPrompt(players, displayMode, scoring))}
                </p>
                {ready && configuring && (
                  <div className="break-note">
                    {hold ? (
                      <b>{autoplayPaused}</b>
                    ) : (
                      counting && <b>{present ? startingIn(seconds) : stepIn}</b>
                    )}
                    <span>{gestureHelp}</span>
                  </div>
                )}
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
                      {recovering ? t('Next', '下一拍') : t('First', '第一拍')} · {firstMove.name}
                      <small>
                        {configuring && playerMode === 'duo' && players.some((p) => !p.body)
                          ? t(
                              'Duo is locked. Choose Solo to dance alone.',
                              '已锁定双人，一个人跳请选「单人」',
                            )
                          : hint
                            ? t(
                                'Start now. Scoring begins when you’re in view.',
                                '可先开始，入镜后自动计分',
                              )
                            : t('Hit the pose when the ring closes', '圆环收拢时摆到位')}
                      </small>
                    </span>
                  </div>
                )}
                {status ? (
                  <button className="secondary" onClick={remote ? phone.refresh : cam.retry}>
                    <RefreshCw />
                    {remote ? t('New code', '刷新二维码') : t('Reconnect', '重新连接')}
                  </button>
                ) : (
                  <button
                    className="primary"
                    disabled={!ready}
                    onClick={() => start(mode, recovering)}
                  >
                    <Play fill="currentColor" />
                    {recovering ? t('Resume dance', '继续跟跳') : t('Start dancing', '开始跟跳')}
                  </button>
                )}
                <p className="note">
                  <ShieldCheck />
                  {phonePreview
                    ? t(
                        'Your preview shrinks when you start. Hide it anytime.',
                        '开跳后画面缩为小窗，可随时隐藏',
                      )
                    : remote && ready
                      ? t(
                          'Tap “Show on TV” on your phone to see yourself here.',
                          '在手机上点「开启大屏预览」可查看自己',
                        )
                      : remote
                        ? t(
                            'Photos appear only if allowed on your phone.',
                            '头像仅在手机允许后显示',
                          )
                        : t(
                            'Your photo appears in results and clears on exit or song change.',
                            '本局结算显示头像，换歌或退出即清除。',
                          )}
                </p>
                <div className="setup-actions">
                  {!remote && <CameraPicker cam={cam} />}
                  <button className="text" onClick={() => start('practice')}>
                    {t('Practice first', '先自由练习')}
                  </button>
                  <Diagnostics />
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
            <h2>{t('Paused', '已暂停')}</h2>
            {error && <p role="alert">{error}</p>}
            {!practice && !demo && ready && (
              <details className="delay">
                <summary>
                  {t('Display delay', '投屏延迟补偿')} · {displayDelay} ms
                </summary>
                <p>
                  {t(
                    'If the TV makes you look late, raise this gradually. It affects future beats only.',
                    '跟着电视跳却总被判晚时，逐步调高。只影响接下来的评分。',
                  )}
                </p>
                <input
                  type="range"
                  aria-label={t('Display delay', '投屏延迟补偿')}
                  aria-valuetext={displayDelay + t(' milliseconds', ' 毫秒')}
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
                <p role="status">
                  {status ||
                    phoneHint ||
                    t('Camera signal lost. Waiting for video…', '摄像头信号中断，正在等待画面恢复')}
                </p>
                <p>
                  {t(
                    `${saved} saved · Reconnect to resume here`,
                    `已保留 ${saved} · 重连后可以从这里继续`,
                  )}
                </p>
                <button className="primary" onClick={reconnect}>
                  {t('Reconnect', '重新连接')}
                </button>
              </>
            ) : (
              <div className="twins">
                <button className="primary" onClick={() => start(mode, true)}>
                  <Play />
                  {t('Resume', '继续')}
                </button>
                <button
                  className="secondary"
                  onClick={() => (demo || practice ? start(mode) : prepare(track))}
                >
                  <RotateCcw />
                  {t('Restart', '重来')}
                </button>
              </div>
            )}
            <div className="setup-actions">
              {local && <CameraPicker cam={cam} />}
              <button className="text" onClick={exit}>
                {t('Back to library', '返回曲库')}
              </button>
              {!practice && !demo && <Diagnostics />}
            </div>
          </section>
        )}
      </div>
      {state === 'playing' && (
        <Stage
          {...{ track, judge, time, frame, practice, demo, pause, buffering, model }}
          partner={partner && { judge: partner, frame: players[1] }}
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
              ? t('Demo score · Not saved', '模拟成绩 · 不记纪录')
              : practice
                ? t('Practice complete', '练习完成')
                : partner
                  ? t('Duo scores · ', '双人成绩 · ') + scoringNames[scoring]
                  : record
                    ? t('New personal best · ', '新的个人最佳 · ') + scoringNames[scoring]
                    : t('Your score · ', '本次成绩 · ') + scoringNames[scoring]}
          </div>
          <h2>{track.title}</h2>
          {!practice && (
            <>
              {partner ? (
                <div
                  className="pair-results"
                  role="group"
                  aria-label={t('Choose a dancer to review', '选择复盘玩家')}
                >
                  {[judge, partner].map((card, i) => (
                    <button
                      key={i}
                      className={'p' + (i + 1)}
                      aria-pressed={selected === i}
                      aria-label={t(`View P${i + 1} score`, `查看 P${i + 1} 成绩`)}
                      onClick={() => {
                        setSelected(i)
                        if (resting) setHold(true)
                      }}
                    >
                      <strong>
                        {!demo && <Portrait src={photos[i]} player={i + 1} />}P{i + 1}
                      </strong>
                      <span className="final-score">{card.score}</span>
                      <small>{t(`Best combo ${card.longest}`, `最长 ${card.longest} 连击`)}</small>
                    </button>
                  ))}
                </div>
              ) : (
                <div className="final-score">
                  {!demo && <Portrait src={photos[0]} />}
                  {judge.score}
                  <small> / 10,000</small>
                </div>
              )}
              <div className="summary">
                {partner && <b className={'p' + (selected + 1)}>P{selected + 1}</b>}
                <span>
                  {t('Perfect', '完美动作')}{' '}
                  <b>
                    {result.hits.filter((hit) => hit.grade === 'PERFECT').length}/{cues.length}
                  </b>
                </span>
                <span>
                  {partner ? (
                    <>
                      {t('Best move', '最高单拍')}{' '}
                      <b>{Math.max(...result.hits.map((h) => h.score))}</b>
                    </>
                  ) : (
                    <>
                      {t('Best combo', '最长连击')} <b>{judge.longest}</b>
                    </>
                  )}
                </span>
              </div>
              {resting && (
                <div className="intermission">
                  <div>
                    <strong>{restLabel(seconds, hold)}</strong>
                    <b>{nextTrack?.title}</b>
                    <span>{gestureHelp}</span>
                  </div>
                  <button className="secondary" onClick={() => setHold(!hold)}>
                    {autoplayToggle(hold)}
                  </button>
                  <button
                    className="circle"
                    aria-label={t('End autoplay and turn off camera', '结束连播并关闭镜头')}
                    onClick={stopRest}
                  >
                    <X />
                  </button>
                </div>
              )}
              <p className="note">
                {photoNote && photoNote + ' · '}
                {!result.hits.some((hit) => hit.pose)
                  ? t(
                      'No moves captured. Step back to show your shoulders and hips.',
                      '本局未捕捉到动作，请退后让肩膀和腰入镜',
                    )
                  : partner
                    ? t(
                        'Tap a score to switch dancers · 10,000 points each',
                        '点选分数切换玩家 · 每人满分 10,000',
                      )
                    : t(
                        'Pose match · Timing and movement scored separately',
                        '动作匹配度 · 节拍与动作变化另计',
                      )}
              </p>
              <Parts
                values={Array.from(
                  { length: 5 },
                  (_, i) =>
                    result.hits.reduce((total, hit) => total + hit.parts[i], 0) / cues.length,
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
              {t('Dance again', '再跳一次')}
            </button>
            <button className="secondary" onClick={exit}>
              {t('Back to library', '返回曲库')}
            </button>
          </div>
          <div className="after-song" onClickCapture={resting ? stopRest : undefined}>
            {!practice && (
              <Review
                key={selected}
                {...{ demo, track, displayDelay }}
                judge={result}
                player={partner ? 'P' + (selected + 1) : undefined}
                audio={audio.current!}
                phone={remote ? phone : undefined}
              />
            )}
            {nextTrack && (
              <button className="text" onClick={() => prepare(nextTrack, resting)}>
                <span>
                  {t('Next song', '下一首')}
                  <span className="next-title"> · {nextTrack.title}</span>
                </span>
                <ChevronRight />
              </button>
            )}
            {!practice && !demo && <Diagnostics />}
          </div>
        </section>
      )}
    </main>
  )
}
