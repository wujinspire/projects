import { ArrowLeft, Camera } from 'lucide-react'
import { useLayoutEffect, useRef, useState } from 'react'

import { stage } from './catalog'
import { drillRange } from './dance'
import type { Cue, Track } from './dance'
import { captureTime, empty, Judge, windowSec } from './score'
import type { Frame, Hit } from './score'
import { SpeedPicker, Stage } from './Stage'
import { CameraView, useCamera } from './vision'

type Props = {
  track: Track
  judge: Judge
  cue: Cue
  audio: HTMLAudioElement
  displayDelay: number
  close: () => void
}

export function Drill({ track, judge, cue, audio, displayDelay, close }: Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  const { start, end } = drillRange(track, cue)
  const [time, setTime] = useState(start)
  const [round, setRound] = useState(1)
  const [paused, setPaused] = useState(false)
  const [showSelf, setShowSelf] = useState(false)
  const [checking, setChecking] = useState(false)
  const [result, setResult] = useState<Hit | null>(null)
  const attempt = useRef<Judge | null>(null)
  const cam = useCamera(showSelf || checking, checking ? check : undefined)

  function check(frame: Frame, latency: number) {
    if (audio.paused || audio.seeking || latency >= 500) return
    const t = captureTime(audio, latency + displayDelay)
    if (!attempt.current && t < cue.time + windowSec) attempt.current = new Judge([cue])
    const current = attempt.current
    if (!current || current.hits.length) return
    current.sample(t, frame.body)
    if (current.hits.length) setResult(current.hits[0])
  }

  function toggleCheck() {
    attempt.current = null
    setResult(null)
    setChecking(!checking)
    setShowSelf(!checking)
  }

  function toggle() {
    if (audio.paused) void audio.play().catch(() => setPaused(true))
    else audio.pause()
  }

  useLayoutEffect(() => {
    dialog.current!.showModal()
    dialog.current!.focus()
    const pause = () => setPaused(true)
    const resume = () => setPaused(false)
    const hide = () => {
      if (document.hidden) audio.pause()
    }
    audio.addEventListener('pause', pause)
    audio.addEventListener('play', resume)
    document.addEventListener('visibilitychange', hide)
    audio.playbackRate = 0.75
    audio.currentTime = start
    void audio.play().catch(pause)
    let id = 0
    let previous = -1
    function tick() {
      id = requestAnimationFrame(tick)
      if (audio.currentTime >= end) {
        attempt.current = null
        const ended = audio.ended
        audio.currentTime = start
        setRound((value) => value + 1)
        if (ended && !document.hidden) void audio.play().catch(pause)
      }
      if (Math.abs(audio.currentTime - previous) < 0.025) return
      previous = audio.currentTime
      setTime(previous)
    }
    tick()
    return () => {
      cancelAnimationFrame(id)
      document.removeEventListener('visibilitychange', hide)
      audio.removeEventListener('pause', pause)
      audio.removeEventListener('play', resume)
      audio.pause()
      audio.playbackRate = 1
    }
  }, [audio, start, end])

  return (
    <dialog
      ref={dialog}
      className={
        'drill game center playing training' + (showSelf || checking ? ' with-mirror' : '')
      }
      aria-label="分段练习"
      style={{ backgroundImage: 'url(' + stage(track) + ')' }}
      onClose={close}
      onKeyDown={(e) => {
        if (e.code === 'Space' && e.target === dialog.current && !e.repeat) {
          e.preventDefault()
          toggle()
        }
      }}
    >
      <div className={showSelf ? 'self-view' : 'camera-root'}>
        <CameraView cam={cam} visible={showSelf} />
      </div>
      <Stage
        {...{ track, judge, time, audio }}
        practice
        demo={false}
        frame={empty}
        pause={toggle}
        mirror={{ visible: showSelf, toggle: () => setShowSelf(!showSelf) }}
        drill={{ cue, start, end, paused, checking }}
      />
      <aside className="drill-controls">
        <strong>{paused ? '已暂停' : '第 ' + round + ' 遍'}</strong>
        <SpeedPicker audio={audio} />
        <section className="drill-check">
          {checking && (
            <output className="drill-rating">
              <strong>{cam.status ? '等待画面' : result ? result.score + ' / 100' : '准备'}</strong>
              <span>
                {cam.retryable
                  ? '检查本机摄像头'
                  : cam.status || (result ? result.hint || '保持这个节奏' : '看重点动作')}
              </span>
            </output>
          )}
          <button
            className="secondary"
            title={checking ? '关闭本机摄像头' : '使用本机摄像头为重点动作评分'}
            onClick={toggleCheck}
            aria-pressed={checking}
          >
            <Camera /> {checking ? '停止评分' : '单拍评分'}
          </button>
        </section>
        <button className="secondary" onClick={() => dialog.current?.close()}>
          <ArrowLeft /> 返回复盘
        </button>
      </aside>
    </dialog>
  )
}
