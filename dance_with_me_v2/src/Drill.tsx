import { ArrowLeft } from 'lucide-react'
import { useLayoutEffect, useRef, useState } from 'react'

import { stage } from './catalog'
import { drillRange } from './dance'
import type { Cue, Track } from './dance'
import { empty } from './score'
import type { Judge } from './score'
import { Stage } from './Stage'
import { CameraView, useCamera } from './vision'

type Props = {
  track: Track
  judge: Judge
  cue: Cue
  audio: HTMLAudioElement
  close: () => void
}

export function Drill({ track, judge, cue, audio, close }: Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  const { start, end } = drillRange(track, cue)
  const [time, setTime] = useState(start)
  const [round, setRound] = useState(1)
  const [paused, setPaused] = useState(false)
  const [speed, setSpeed] = useState(0.75)
  const [showSelf, setShowSelf] = useState(false)
  const cam = useCamera(showSelf)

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
      className={'drill game center playing' + (showSelf ? ' with-mirror' : '')}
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
        drill={{ cue, start, end, paused }}
      />
      <aside className="drill-controls">
        <strong>{paused ? '已暂停' : '第 ' + round + ' 遍'}</strong>
        <div role="group" aria-label="练习速度">
          {[0.5, 0.75, 1].map((rate) => (
            <button
              key={rate}
              aria-pressed={speed === rate}
              onClick={() => {
                audio.playbackRate = rate
                setSpeed(rate)
              }}
            >
              {rate}×
            </button>
          ))}
        </div>
        <button className="secondary" onClick={() => dialog.current?.close()}>
          <ArrowLeft /> 返回复盘
        </button>
      </aside>
    </dialog>
  )
}
