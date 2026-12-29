import { ArrowLeft, Camera } from 'lucide-react'
import { useEffectEvent, useLayoutEffect, useRef, useState } from 'react'

import { playMusic, stage } from './catalog'
import { drillRange } from './dance'
import type { Cue, Track } from './dance'
import { t } from './i18n'
import type { Command } from './pair'
import { captureTime, empty, Judge, pastWindow, signalTimeoutMs, solo } from './score'
import type { Hit, Players } from './score'
import { SpeedPicker, Stage, useAvatar } from './Stage'
import { CameraView, PhoneMirror, useCamera } from './vision'
import type { PhoneLink } from './vision'

type Props = {
  track: Track
  judge: Judge
  cue: Cue
  audio: HTMLAudioElement
  displayDelay: number
  phone?: PhoneLink
  close: () => void
}

export function Drill({ track, judge, cue, audio, displayDelay, phone, close }: Props) {
  const model = useAvatar(track.stage)
  const dialog = useRef<HTMLDialogElement>(null)
  const { start, end } = drillRange(track, cue)
  const [time, setTime] = useState(start)
  const [round, setRound] = useState(1)
  const [paused, setPaused] = useState(false)
  const [showSelf, setShowSelf] = useState(false)
  const [checking, setChecking] = useState(false)
  const [result, setResult] = useState<Hit | null>(null)
  const attempt = useRef<Judge | null>(null)
  const [phoneStatus, setPhoneStatus] = useState('')
  const cam = useCamera(!phone && (showSelf || checking), checking ? check : undefined)
  const status = phone ? phoneStatus : cam.status
  const relay = phone?.drill
  const peer = phone?.peer.current
  const canMirror = !phone || (!phone.status && checking && phone.preview !== null)
  const visible = canMirror && showSelf

  function check(players: Players, latency: number) {
    if (audio.paused || audio.seeking || audio.readyState < 3 || latency >= signalTimeoutMs) return
    const t = captureTime(audio, latency + displayDelay)
    if (!attempt.current && !pastWindow(t, cue)) attempt.current = new Judge([cue], judge.scoring)
    const current = attempt.current
    if (!current || current.hits.length) return
    current.sample(t, solo(players).body)
    if (current.hits.length) setResult(current.hits[0])
  }

  function enableCheck(enabled: boolean) {
    attempt.current = null
    setResult(null)
    setChecking(enabled)
    setShowSelf(enabled && !phone)
  }

  const capture = useEffectEvent((frame: Players, latency: number) => {
    if (!checking) return
    if (phoneStatus) setPhoneStatus('')
    check(frame, latency)
  })

  const control = useEffectEvent(({ action }: Command) => {
    if (action === 'drill-end') dialog.current?.close()
    if (action === 'preview-on') setShowSelf(true)
    if (action === 'check-on' || action === 'check-off') {
      setPhoneStatus(t('Waiting for phone video', '等待手机画面'))
      enableCheck(action === 'check-on')
    }
    if (action === 'camera-loading') setPhoneStatus(t('Phone loading…', '手机正在加载'))
    if (action === 'camera-lost') setPhoneStatus(t('Retry on your phone', '请在手机上重试'))
  })

  useLayoutEffect(() => {
    if (!relay || !peer) return
    relay.current = { capture, control }
    peer.send({ action: 'drill', move: cue.name })
    return () => {
      relay.current = null
      peer.send({ action: 'drill-end' })
    }
  }, [relay, peer, cue])

  function toggleMirror() {
    peer?.send({ action: showSelf ? 'mirror-hide' : 'mirror-show' })
    setShowSelf(!showSelf)
  }

  function toggle() {
    if (audio.paused) void playMusic(audio, true).catch(() => setPaused(true))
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
    void playMusic(audio).catch(pause)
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
      className={'drill game center playing training' + (visible || checking ? ' with-mirror' : '')}
      aria-label={t('Practice loop', '分段练习')}
      style={{ backgroundImage: 'url(' + stage(track) + ')' }}
      onClose={close}
      onKeyDown={(e) => {
        if (e.code === 'Space' && e.target === dialog.current && !e.repeat) {
          e.preventDefault()
          toggle()
        }
      }}
    >
      <div className={visible ? 'self-view' : 'camera-root'}>
        {phone ? (
          visible && <PhoneMirror preview={phone.preview} />
        ) : (
          <CameraView cam={cam} visible={visible} />
        )}
      </div>
      <Stage
        {...{ track, judge, time, audio, model }}
        practice
        demo={false}
        frame={empty}
        pause={toggle}
        mirror={canMirror ? { visible, toggle: toggleMirror } : undefined}
        drill={{ cue, start, end, paused, checking }}
      />
      <aside className="drill-controls">
        <strong>
          {paused ? t('Paused', '已暂停') : t('Loop ' + round, '第 ' + round + ' 遍')}
        </strong>
        <SpeedPicker audio={audio} />
        <section className="drill-check">
          {phone && (phone.status || !checking) ? (
            <span>
              {phone.status
                ? t('Phone disconnected', '手机连接已断开')
                : t('Tap “Score move” on your phone', '在手机点「单拍评分」')}
            </span>
          ) : (
            <>
              {checking && (
                <output className="drill-rating">
                  <strong>
                    {status
                      ? t('Waiting for video', '等待画面')
                      : result
                        ? result.score + ' / 100'
                        : t('Ready', '准备')}
                  </strong>
                  <span>
                    {cam.retryable
                      ? t('Check your camera', '检查本机摄像头')
                      : status ||
                        (result
                          ? result.hint || t('Keep that rhythm', '保持这个节奏')
                          : t('Watch the focus move', '看重点动作'))}
                  </span>
                </output>
              )}
              <button
                className="secondary"
                title={
                  checking
                    ? t('Turn off camera', '关闭摄像头')
                    : t('Score the focus move with this camera', '使用本机摄像头为重点动作评分')
                }
                onClick={() => {
                  peer?.send({ action: 'check-off' })
                  enableCheck(!checking)
                }}
                aria-pressed={checking}
              >
                <Camera /> {checking ? t('Stop scoring', '停止评分') : t('Score move', '单拍评分')}
              </button>
            </>
          )}
        </section>
        <button className="secondary" onClick={() => dialog.current?.close()}>
          <ArrowLeft /> {t('Review', '返回复盘')}
        </button>
      </aside>
    </dialog>
  )
}
