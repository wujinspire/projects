import { ChevronLeft, ChevronRight, ListChecks, X } from 'lucide-react'
import { useRef, useState } from 'react'

import { clock } from './catalog'
import type { Judge } from './score'
import { IconPose, Parts } from './Stage'

export function Review({ judge }: { judge: Judge }) {
  const { hits, cues } = judge
  const dialog = useRef<HTMLDialogElement>(null)
  const [index, setIndex] = useState(
    () => hits.reduce((worst, h) => (h.score < worst.score ? h : worst)).index,
  )
  const cue = cues[index]
  const hit = hits[index]
  const delay = Math.round(hit.delta * 1000)
  const timing =
    Math.abs(delay) < 50 ? '正拍' : (delay > 0 ? '晚 ' : '早 ') + Math.abs(delay) + ' ms'
  return (
    <>
      <button className="text review-open" onClick={() => dialog.current?.showModal()}>
        <ListChecks /> 动作复盘
      </button>
      <dialog className="review" ref={dialog} aria-label="动作复盘">
        <button
          className="circle close"
          aria-label="关闭复盘"
          onClick={() => dialog.current?.close()}
        >
          <X />
        </button>
        <div className="kicker">
          {clock(cue.time)} · 第 {index + 1} / {hits.length} 个动作
        </div>
        <div className="review-pose">
          <IconPose cue={cue} values={hit.parts} />
          <div>
            <h2>{cue.name}</h2>
            <strong className={hit.grade}>
              {hit.grade} · {hit.score}/100
            </strong>
            <p>{hit.hint || '保持这个节奏'}</p>
          </div>
        </div>
        <Parts values={hit.parts} />
        <p className="factors">
          <span>
            节拍 × {Math.round(hit.rhythm * 100)}% {hit.rhythm > 0 && ' · ' + timing}
          </span>
          <span>动作变化 × {Math.round(hit.motion * 100)}%</span>
        </p>
        <p className="note">
          图中是目标动作，颜色表示各部位的匹配度。五项分值相加后，乘以节拍和动作变化系数。
        </p>
        <div className="scrub">
          <button
            className="circle"
            aria-label="上个动作"
            disabled={!index}
            onClick={() => setIndex(index - 1)}
          >
            <ChevronLeft />
          </button>
          <input
            type="range"
            aria-label="选择动作"
            min={1}
            max={hits.length}
            value={index + 1}
            onChange={(e) => setIndex(+e.target.value - 1)}
          />
          <button
            className="circle"
            aria-label="下个动作"
            disabled={index === hits.length - 1}
            onClick={() => setIndex(index + 1)}
          >
            <ChevronRight />
          </button>
        </div>
      </dialog>
    </>
  )
}
