import { ClipboardList, X } from 'lucide-react'
import { useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import { songs } from './catalog'
import type { Command } from './pair'
import { scoringNames } from './score'

const key = 'dance-diagnostics'
const history = () => localStorage.getItem(key) || ''

export function logEvent(message: string) {
  const time = new Date().toLocaleString('zh-CN', { hour12: false })
  const lines = [time + '  ' + message, ...history().split('\n')]
  localStorage.setItem(key, lines.slice(0, 60).join('\n').trim())
}

export function logRound(command: Command) {
  const { action, song, selection, scoring, visible, score, second } = command
  const title = songs.find((s) => s.id === song)?.title
  if (!title) return
  if (action === 'playing' && selection && scoring && Number.isInteger(visible)) {
    const choice = selection === 'auto' ? '自动' : selection === 'duo' ? '手选双人' : '手选单人'
    const count = second === undefined ? '单人' : '双人'
    const mode = `${choice} → ${count} · 检出 ${visible} 人 · ${scoringNames[scoring]}`
    logEvent(`${title} 开场 · ${mode}`)
  }
  if (action === 'done' && Number.isInteger(score)) {
    const totals = Number.isInteger(second) ? 'P1 ' + score + ' · P2 ' + second : score + ' 分'
    const { captured, beats } = command
    const coverage =
      Array.isArray(captured) &&
      captured.length === (second === undefined ? 1 : 2) &&
      captured.every(Number.isInteger) &&
      Number.isInteger(beats)
        ? ' · 捕捉到动作 ' + captured.map((n, i) => `P${i + 1} ${n}/${beats} 拍`).join(' · ')
        : ''
    logEvent(title + ' 结算 · ' + totals + coverage)
  }
}

export function Diagnostics() {
  const dialog = useRef<HTMLDialogElement>(null)
  const content = useRef<HTMLTextAreaElement>(null)
  const [text, setText] = useState('')
  const [copied, setCopied] = useState('')

  function open() {
    setText(history())
    setCopied('')
    dialog.current!.showModal()
  }

  function copy() {
    const select = () => {
      content.current!.select()
      setCopied('请手动复制选中的文字')
    }
    if (!navigator.clipboard) return select()
    navigator.clipboard.writeText(text).then(() => setCopied('已复制'), select)
  }

  return (
    <>
      <button className="text diagnostics-open" onClick={open}>
        <ClipboardList /> 诊断记录
      </button>
      {createPortal(
        <dialog className="diagnostics" ref={dialog} aria-label="诊断记录">
          <button
            className="circle close"
            onClick={() => dialog.current?.close()}
            aria-label="关闭记录"
          >
            <X />
          </button>
          <h2>诊断记录</h2>
          <p>仅本浏览器最近 60 条，最新的在上面。不上传记录，不保存画面、人脸或关节点。</p>
          <textarea
            ref={content}
            readOnly
            aria-label="本机记录"
            value={text.replaceAll('\n', '\n\n')}
            placeholder="还没有记录"
          />
          <div className="twins">
            <button className="primary" disabled={!text} onClick={copy}>
              复制记录
            </button>
            <button
              className="secondary"
              disabled={!text}
              onClick={() => {
                localStorage.removeItem(key)
                setText('')
                setCopied('已清空本机记录')
              }}
            >
              清空记录
            </button>
          </div>
          {copied && <p role="status">{copied}</p>}
        </dialog>,
        document.body,
      )}
    </>
  )
}
