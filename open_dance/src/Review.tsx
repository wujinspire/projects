import { ChevronLeft, ChevronRight, ListChecks, Repeat, X } from 'lucide-react'
import { useImperativeHandle, useRef, useState } from 'react'

import { clock } from './catalog'
import type { Pose, Track } from './dance'
import { Drill } from './Drill'
import { t } from './i18n'
import { parts, visible } from './score'
import type { Judge } from './score'
import { IconPose, Parts } from './Stage'
import type { PhoneLink } from './vision'

function fitPose(pose: Pose) {
  const points = parts
    .map((key) => pose[key])
    .filter(visible)
    .flat()
  const radius = Math.max(
    320,
    Math.abs(pose.head.x) + 50,
    Math.abs(pose.head.y + 227) + 50,
    ...points.map((p) => Math.max(Math.abs(p.x), Math.abs(p.y + 235)) + 25),
  )
  return 320 / radius
}

type Props = {
  judge: Judge
  demo: boolean
  track: Track
  audio: HTMLAudioElement
  displayDelay: number
  player?: string
  phone?: PhoneLink
}

export function Review({ judge, demo, track, audio, displayDelay, phone, player }: Props) {
  const { hits, cues } = judge
  const dialog = useRef<HTMLDialogElement>(null)
  const [practicing, setPracticing] = useState(false)
  useImperativeHandle(
    phone?.practice,
    () => () => {
      dialog.current!.showModal()
      setPracticing(true)
    },
    [],
  )
  const [index, setIndex] = useState(
    () => hits.reduce((worst, h) => (h.score < worst.score ? h : worst)).index,
  )
  const cue = cues[index]
  const hit = hits[index]
  const pose = hit.pose
  const label = player
    ? t(player + '’s pose', player + ' 的动作')
    : demo
      ? t('Demo pose', '模拟动作')
      : t('Your pose', '你的动作')
  const scale = pose ? fitPose(pose) : 1
  const weak = hits.find((h) => h.index > index && h.score < 90) ?? hits.find((h) => h.score < 90)
  const delay = Math.round(hit.delta * 1000)
  const timing =
    Math.abs(delay) < 50
      ? t('On beat', '正拍')
      : t(
          Math.abs(delay) + (delay > 0 ? ' ms late' : ' ms early'),
          (delay > 0 ? '晚 ' : '早 ') + Math.abs(delay) + ' ms',
        )
  return (
    <>
      <button className="text review-open" onClick={() => dialog.current?.showModal()}>
        <ListChecks /> {t('Review', '动作复盘')}
      </button>
      <dialog className="review" ref={dialog} aria-label={t('Review', '动作复盘')}>
        <button
          className="circle close"
          aria-label={t('Close review', '关闭复盘')}
          onClick={() => dialog.current?.close()}
        >
          <X />
        </button>
        <div className="kicker">
          {player && player + ' · '}
          {clock(cue.time)} ·{' '}
          {t(`Move ${index + 1} / ${hits.length}`, `第 ${index + 1} / ${hits.length} 个动作`)}
        </div>
        <div className="review-pose">
          <figure>
            <IconPose cue={cue} scale={scale} />
            <figcaption>{t('Target pose', '目标动作')}</figcaption>
          </figure>
          <figure>
            {pose ? (
              <IconPose cue={{ name: label, pose }} values={hit.parts} scale={scale} />
            ) : (
              <div className="no-pose">{t('Offscreen', '未入镜')}</div>
            )}
            <figcaption>{label}</figcaption>
          </figure>
          <div className="review-detail">
            <h2>{cue.name}</h2>
            <small>{cue.tip}</small>
            <strong className={hit.grade}>
              {hit.grade} · {hit.score}/100
            </strong>
            <p>{hit.hint || t('Keep that rhythm', '保持这个节奏')}</p>
          </div>
        </div>
        <Parts values={hit.parts} pose={pose} />
        <p className="factors">
          <span>
            {t('Timing', '节拍')} × {Math.round(hit.rhythm * 100)}%{' '}
            {hit.rhythm > 0 && ' · ' + timing}
          </span>
          <span>
            {t('Movement', '动作变化')} × {Math.round(hit.motion * 100)}%
          </span>
        </p>
        <p className="note">
          {t(
            'Your best frame on this beat. Colors show scores. Unseen body parts are blank.',
            '取本拍最高分的一帧。颜色对应分值，未识别的部位留空。',
          )}
        </p>
        <div className="scrub">
          <button
            className="circle"
            aria-label={t('Previous move', '上个动作')}
            disabled={!index}
            onClick={() => setIndex(index - 1)}
          >
            <ChevronLeft />
          </button>
          <div className="timeline">
            <div aria-hidden="true">
              {hits.map((h) => (
                <i
                  key={h.index}
                  className={h.grade}
                  style={{ height: 25 + 0.75 * h.score + '%' }}
                />
              ))}
            </div>
            <input
              type="range"
              aria-label={t('Choose a move', '选择动作')}
              aria-valuetext={t(
                `Move ${index + 1}, ${cue.name}, ${hit.score} points`,
                `第 ${index + 1} 个，${cue.name}，${hit.score} 分`,
              )}
              min={1}
              max={hits.length}
              value={index + 1}
              onChange={(e) => setIndex(+e.target.value - 1)}
            />
          </div>
          <button
            className="circle"
            aria-label={t('Next move', '下个动作')}
            disabled={index === hits.length - 1}
            onClick={() => setIndex(index + 1)}
          >
            <ChevronRight />
          </button>
        </div>
        <div className="review-actions">
          {weak && weak.index !== index && (
            <button className="text skip-weak" onClick={() => setIndex(weak.index)}>
              {t('Next weak spot', '下个易错动作')} <ChevronRight />
            </button>
          )}
          <button className="primary" onClick={() => setPracticing(true)}>
            <Repeat /> {t('Practice loop', '练这一段')}
          </button>
        </div>
      </dialog>
      {practicing && (
        <Drill
          {...{ track, judge, cue, audio, displayDelay, phone }}
          close={() => setPracticing(false)}
        />
      )}
    </>
  )
}
