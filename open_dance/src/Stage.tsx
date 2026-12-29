import {
  Camera,
  ChevronRight,
  Maximize,
  Pause,
  PictureInPicture2,
  Play,
  Rewind,
  Volume2,
  VolumeX,
  Zap,
} from 'lucide-react'
import { useEffect, useEffectEvent, useRef, useState } from 'react'

import type { avatar } from './avatar'
import { clock } from './catalog'
import { coach, coachWidth, pictogram } from './coach'
import { clamp, danceAt, target as poseFor } from './dance'
import type { Cue, Pose, Track } from './dance'
import { t } from './i18n'
import { Logo } from './Logo'
import { MusicClock } from './musicClock'
import { guidance, labels, parts, scoringNames, visible, visibleTorso, weights } from './score'
import type { Frame, Judge } from './score'

type Props = {
  track: Track
  model: ReturnType<typeof avatar>
  judge: Judge
  time: number
  frame: Frame
  partner?: { judge: Judge; frame: Frame }
  practice: boolean
  demo: boolean
  pause: () => void
  audio: HTMLAudioElement
  buffering?: boolean
  seek?: (seconds: number) => void
  mirror?: { visible: boolean; toggle: () => void }
  drill?: { start: number; end: number; cue: Cue; paused: boolean; checking: boolean }
}

const rating = (value: number) => (value > 0.8 ? 'ok' : value > 0.5 ? 'fair' : 'bad')

type IconProps = {
  cue: Pick<Cue, 'pose' | 'name'>
  active?: boolean
  values?: number[]
  scale?: number
}

export function IconPose({ cue, active = false, values, scale = 1 }: IconProps) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const c = ref.current!.getContext('2d')!
    const style = getComputedStyle(c.canvas)
    const colors = values?.map((v) => style.getPropertyValue('--' + rating(v)))
    c.clearRect(0, 0, 240, 240)
    c.save()
    c.translate(120 * (1 - scale), 120 * (1 - scale))
    c.scale(scale, scale)
    pictogram(c, cue.pose, active, colors)
    c.restore()
  }, [cue, active, values, scale])
  return <canvas width="240" height="240" ref={ref} aria-label={cue.name} />
}

export function useAvatar(skin?: number) {
  const [model, setModel] = useState<ReturnType<typeof avatar>>(null)
  useEffect(() => {
    setModel(null)
    if (skin === undefined) return
    let instance: ReturnType<typeof avatar> = null
    let closed = false
    import('./avatar')
      .then(({ avatar }) => {
        if (closed) return
        instance = avatar(document.createElement('canvas'), skin)
        instance?.draw(poseFor('rest'), 0, 64, 64, 0.1)
        setModel(instance)
      })
      .catch(() => {
        instance?.dispose()
        instance = null
      })
    return () => {
      closed = true
      instance?.dispose()
    }
  }, [skin])
  return model?.skin === skin ? model : null
}

function Dancer({
  track,
  judge,
  audio,
  model,
}: Pick<Props, 'track' | 'judge' | 'audio' | 'model'>) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current!
    const c = canvas.getContext('2d')!
    const container = canvas.parentElement!
    if (model) container.appendChild(model.canvas)
    const clock = new MusicClock()
    let id = 0
    let lastDraw = -1
    function resize() {
      const { clientWidth, clientHeight } = container
      const density = Math.min(
        Math.max(1.25, devicePixelRatio),
        2,
        1440 / Math.max(clientWidth, clientHeight),
      )
      const w = Math.round(clientWidth * density)
      const h = Math.round(clientHeight * density)
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w
        canvas.height = h
        lastDraw = -1
      }
    }
    const observer = new ResizeObserver(resize)
    observer.observe(container)
    resize()
    function draw(now: number) {
      id = requestAnimationFrame(draw)
      const { width: w, height: h } = canvas
      const t = clock.read(audio, now)
      if (!w || !h || t === lastDraw) return
      lastDraw = t
      const beat = ((t - track.offset) * track.bpm) / 60
      const i = judge.cues.findIndex((cue) => cue.time > t)
      const pose = danceAt(judge.cues, i < 0 ? judge.cues.length : i, beat)
      c.clearRect(0, 0, w, h)
      c.save()
      const scale = Math.min(h / 624, w / coachWidth)
      c.translate(w / 2, h * 0.54 + scale * 222)
      c.scale(scale, scale)
      c.fillStyle = '#1d0d46a0'
      c.beginPath()
      c.ellipse(0, 32, 165, 19, 0, 0, Math.PI * 2)
      c.fill()
      const phase = beat - Math.floor(beat)
      c.strokeStyle = 'rgba(255,249,200,' + (1 - phase) * 0.72 + ')'
      c.lineWidth = 4 - 2 * phase
      c.beginPath()
      c.ellipse(0, 29, 155 + 66 * phase, 23 + 11 * phase, 0, 0, Math.PI * 2)
      c.stroke()
      if (model?.draw(pose, beat, w, h, scale)) {
        for (const side of ['left', 'right'] as const) {
          const { contact, yaw } = pose.details![side].shoe
          const weight = clamp(1 + contact.y / 140)
          c.fillStyle = 'rgba(17,7,41,' + weight * 0.64 + ')'
          c.beginPath()
          c.ellipse(
            contact.x - 18 * Math.sin(yaw),
            29,
            36 + 6 * weight,
            5 + 4 * weight,
            0,
            0,
            2 * Math.PI,
          )
          c.fill()
        }
      } else coach(c, pose, beat, track.stage)
      c.restore()
    }
    draw(performance.now())
    return () => {
      cancelAnimationFrame(id)
      observer.disconnect()
      model?.canvas.remove()
    }
  }, [audio, judge, track, model])
  return (
    <div className="dancer" role="img" aria-label={t('Dance coach', '领舞')}>
      <canvas ref={ref} />
    </div>
  )
}

export function Parts({ values, pose }: { values?: number[]; pose?: Pose | null }) {
  return (
    <div className="parts">
      {labels.map((label, i) => {
        const v = values?.[i]
        const missing =
          pose === null ||
          (pose && !(i < parts.length ? visible(pose[parts[i]]) : visibleTorso(pose)))
        return (
          <div key={i} className={missing ? 'missing' : v === undefined ? '' : rating(v)}>
            <span>{label}</span>
            <i>
              <b style={{ width: (v ?? 1) * 100 + '%' }} />
            </i>
            <strong>
              {missing
                ? t('Unseen', '未识别')
                : v === undefined
                  ? weights[i] + '%'
                  : Math.round(v * weights[i]) + '/' + weights[i]}
            </strong>
          </div>
        )
      })}
    </div>
  )
}

export function SpeedPicker({ audio }: { audio: HTMLAudioElement }) {
  const [speed, setSpeed] = useState(audio.playbackRate)
  useEffect(() => {
    const update = () => setSpeed(audio.playbackRate)
    update()
    audio.addEventListener('ratechange', update)
    return () => audio.removeEventListener('ratechange', update)
  }, [audio])
  return (
    <div role="group" aria-label={t('Speed', '练习速度')}>
      {[0.5, 0.75, 1].map((rate) => (
        <button
          key={rate}
          aria-pressed={speed === rate}
          onClick={() => {
            audio.playbackRate = rate
          }}
        >
          {rate}×
        </button>
      ))}
    </div>
  )
}

function PlayerScore({
  judge,
  frame,
  number,
  side,
  demo,
}: Pick<Props, 'judge' | 'frame' | 'demo'> & { number: number; side: string }) {
  const hit = judge.hits.at(-1)
  const cue = judge.cues[hit?.index ?? 0]
  const seen = demo || !!frame.body
  const [away, setAway] = useState(false)
  useEffect(() => {
    if (seen) return setAway(false)
    const timer = window.setTimeout(() => setAway(true), 450)
    return () => clearTimeout(timer)
  }, [seen])
  return (
    <section className={'player-score p' + number} aria-label={'P' + number + t(' score', ' 计分')}>
      <div className="player-line">
        <b>
          P{number} <small>{side}</small>
        </b>
        <strong>
          <Zap fill="currentColor" />
          {judge.combo} {t('combo', '连击')}
        </strong>
      </div>
      <div className="total">{String(judge.score).padStart(5, '0')}</div>
      <div className="player-hit">
        <b className={away ? 'out-of-frame' : hit?.grade} key={hit?.index}>
          {away ? t('Offscreen', '未入镜') : (hit?.grade ?? 'READY')}
        </b>
        <span>{hit ? hit.score + '/100' : t('100 / beat', '每拍 100')}</span>
      </div>
      <div className="player-tip">
        <IconPose cue={cue} values={hit?.parts} />
        <span>
          {away
            ? t('Step back into view', '请回到画面')
            : hit
              ? hit.hint || t('Last · ', '上一拍 · ') + cue.name
              : t('Follow the coach', '跟着领舞跳')}
        </span>
      </div>
    </section>
  )
}

export function Stage({
  track,
  model,
  judge,
  time,
  frame,
  partner,
  practice,
  demo,
  pause,
  audio,
  buffering,
  seek,
  mirror,
  drill,
}: Props) {
  const [muted, setMuted] = useState(audio.muted)
  const toggleMirror = useEffectEvent(() => mirror?.toggle())
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (e.code === 'KeyM' && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey) toggleMirror()
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [])
  const cameraOnly = practice && !drill?.checking
  const mirrorLabel = cameraOnly
    ? mirror?.visible
      ? t('Turn off practice camera', '关闭练习摄像头')
      : t('Turn on practice camera', '开启练习摄像头')
    : mirror?.visible
      ? t('Hide preview', '隐藏小窗')
      : t('Show preview', '显示小窗')
  const period = 60 / track.bpm
  const cues = drill
    ? judge.cues.filter((cue) => cue.time >= drill.start - 0.001 && cue.time < drill.end - 0.001)
    : judge.cues
  const next = cues.findIndex((cue) => cue.time > time - 0.18)
  const index = next < 0 && drill ? 0 : next
  const target = cues[index]
  const upcoming = target && (cues[index + 1] ?? (drill && cues[0]))
  const wrap = next < 0 && drill ? drill.end - drill.start : 0
  const progress = drill ? (time - drill.start) / (drill.end - drill.start) : time / track.duration
  const beats = (judge.cues[0].time - time) / period
  const loading = !drill && (buffering || !audio.readyState)
  const message = time > 0 ? t('Buffering…', '音乐缓冲中…') : t('Loading music…', '正在加载音乐…')
  const hit = judge.hits.at(-1)
  const focus = hit && time - judge.cues[hit.index].time < 1.4
  const remaining = target ? clamp((target.time + wrap - time) / (period * target.span)) : 0
  const hint = guidance(frame.body, frame.face)
  const crossed = partner && (frame.x ?? 0) > (partner.frame.x ?? 1)
  return (
    <>
      <Dancer {...{ track, judge, audio, model }} />
      <div className="hud">
        <Logo />
        <div className="song-title">
          <b role={loading ? 'status' : undefined}>
            {loading ? message : drill ? drill.cue.name : track.title}
          </b>
          <small>
            {drill
              ? drill.checking
                ? t('Focus · Unsaved', '重点动作 · 不记纪录')
                : t('8-beat loop · No score', '8 拍循环 · 不计分')
              : demo
                ? partner
                  ? t('Duo demo · Unsaved', '双人模拟 · 不记纪录')
                  : t('Demo · Unsaved', '模拟跟跳 · 不记纪录')
                : practice
                  ? t('Practice · No score', '自由练习 · 不计分')
                  : (partner ? t('Duo', '双人') : t('Mirror', '镜像跟跳')) +
                    ' · ' +
                    scoringNames[judge.scoring]}
          </small>
        </div>
        <div className="progress">
          {seek ? (
            <input
              type="range"
              aria-label={t('Practice progress', '练习进度')}
              aria-valuetext={clock(time)}
              min={0}
              max={track.duration}
              step={0.1}
              value={time}
              onChange={(e) => seek(+e.target.value)}
            />
          ) : (
            <div>
              <i style={{ width: clamp(progress) * 100 + '%' }} />
            </div>
          )}
          <span>
            {drill
              ? clock(drill.start) + ' – ' + clock(drill.end)
              : clock(time) + ' / ' + clock(track.duration)}
          </span>
        </div>
        {mirror && (
          <button
            className="circle mirror-switch"
            title={mirrorLabel + ' (M)'}
            aria-label={mirrorLabel}
            aria-keyshortcuts="M"
            aria-pressed={mirror.visible}
            onClick={mirror.toggle}
          >
            {cameraOnly ? <Camera /> : <PictureInPicture2 />}
            <span>{cameraOnly ? t('Camera', '镜像') : t('Preview', '小窗')}</span>
          </button>
        )}
        <button
          className="circle audio"
          onClick={() => {
            audio.muted = !muted
            setMuted(!muted)
          }}
          aria-label={muted ? t('Unmute', '取消静音') : t('Mute', '静音')}
        >
          {muted ? <VolumeX /> : <Volume2 />}
        </button>
        {document.fullscreenEnabled && (
          <button
            className="circle expand"
            aria-label={t('Full screen', '全屏')}
            onClick={() =>
              document.fullscreenElement
                ? document.exitFullscreen()
                : document.documentElement.requestFullscreen()
            }
          >
            <Maximize />
          </button>
        )}
        <button
          className="circle"
          aria-label={drill?.paused ? t('Resume', '继续') : t('Pause', '暂停')}
          onClick={pause}
        >
          {drill?.paused ? <Play fill="currentColor" /> : <Pause fill="currentColor" />}
        </button>
      </div>
      {seek && (
        <aside className="drill-controls">
          <strong>{t('Speed', '练习速度')}</strong>
          <SpeedPicker audio={audio} />
          <button
            className="secondary"
            onClick={() => seek(Math.max(0, audio.currentTime - period * 8))}
          >
            <Rewind /> {t('Back 8 beats', '回退八拍')}
          </button>
        </aside>
      )}
      {partner && (
        <aside className="pair-board" aria-label={t('Duo scores', '双人计分')}>
          <PlayerScore
            {...{ judge, frame, demo }}
            number={1}
            side={crossed ? t('Right', '右') : t('Left', '左')}
          />
          <PlayerScore
            {...partner}
            demo={demo}
            number={2}
            side={crossed ? t('Left', '左') : t('Right', '右')}
          />
        </aside>
      )}
      {!practice && !partner && (
        <aside className="score">
          <div className="total">{String(judge.score).padStart(5, '0')}</div>
          <strong>
            <Zap fill="currentColor" size={19} />
            {judge.combo} {t('combo', '连击')}
          </strong>
          <div className="breakdown">
            <span>
              {hit ? judge.cues[hit.index].name : t('Weights', '各部位分值')}
              {hit && <b>{hit.score}/100</b>}
            </span>
            <Parts values={hit?.parts} pose={hit?.pose} />
          </div>
          {focus && (
            <div className="verdict" key={hit.index}>
              <b className={hit.grade}>{hit.grade}</b>
              {hit.hint && hit.hint !== hint && <span>{hit.hint}</span>}
            </div>
          )}
        </aside>
      )}
      <div className="cues">
        {target && (
          <div className={target === drill?.cue ? 'target featured' : 'target'}>
            <label>
              {target === drill?.cue && t('Focus · ', '重点 · ')}
              {remaining < 0.1 ? t('Now!', '现在！') : t('Ready', '准备')}
            </label>
            <div
              className="ring"
              style={{
                background: 'conic-gradient(#d8ff37 ' + remaining * 360 + 'deg,#ffffff50 0deg)',
              }}
            >
              <div>
                <IconPose cue={target} active />
              </div>
            </div>
            <strong>{target.name}</strong>
            <small className="move-tip">{target.tip}</small>
          </div>
        )}
        {upcoming && (
          <div className="next">
            <ChevronRight />
            <IconPose cue={upcoming} />
            <span>{upcoming.name}</span>
          </div>
        )}
      </div>
      {!drill && !loading && beats > 0 && (
        <div className="count" key={Math.ceil(beats)}>
          {beats > 4 ? t('Mirror the coach', '跟我做 · 镜像方向') : Math.ceil(beats)}
        </div>
      )}
      {!loading && beats <= 0 && !practice && !demo && !partner && hint && (
        <div className="warning">{hint}</div>
      )}
      <div className="beatline">
        {[0, 1, 2, 3].map((i) => (
          <i
            key={i}
            className={Math.round((time - track.offset) / period) % 4 === i ? 'lit' : ''}
          />
        ))}
      </div>
    </>
  )
}
