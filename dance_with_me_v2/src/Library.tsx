import {
  ArrowDown,
  AudioLines,
  Bookmark,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Clock3,
  Heart,
  MonitorSmartphone,
  Pause,
  Play,
  Search,
  Shuffle,
  Sparkles,
  Trophy,
  X,
  Zap,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { artwork, best, clock, levels, music, personalBest, playMusic, songs } from './catalog'
import type { Track } from './dance'
import { Diagnostics } from './Diagnostics'
import { Session } from './Session'

const pageSize = 10

export function Logo() {
  return (
    <div className="logo">
      <img src="/beat.svg" alt="" />
      DANCE WITH ME <b>2</b>
    </div>
  )
}

function Difficulty({ level }: { level: number }) {
  return (
    <span className={'level level-' + level}>
      <i>
        {[1, 2, 3].map((n) => (
          <b key={n} className={level >= n ? 'filled' : ''} />
        ))}
      </i>
      {levels[level]}
    </span>
  )
}

function TileBest({ song }: { song: Track }) {
  const score = personalBest(song)
  if (!score) return null
  return (
    <span className="tile-best" title="个人最佳">
      <Trophy /> {score}
    </span>
  )
}

export function Library() {
  const [selected, select] = useState(() => {
    const id = Number(new URLSearchParams(location.search).get('song'))
    return songs.find((s) => s.id === id) ?? songs[0]
  })
  const [mode, setMode] = useState<'choose' | 'phone' | null>(null)
  const [favorites, setFavorites] = useState(() =>
    songs.filter((s) => localStorage.getItem('fav-' + s.id) === '1').map((s) => s.id),
  )
  const [saved, showSaved] = useState(false)
  const [level, setLevel] = useState(0)
  const [query, search] = useState('')
  const [listening, listen] = useState(false)
  const [error, setError] = useState('')
  const audio = useRef<HTMLAudioElement>(null)
  const top = useRef<HTMLDivElement>(null)
  const modal = useRef<HTMLDialogElement>(null)
  const scroll = useRef(0)
  const visible = songs.filter(
    (s) =>
      (!saved || favorites.includes(s.id)) &&
      (!level || s.level === level) &&
      (s.title + ' ' + s.genre).toLowerCase().includes(query.trim().toLowerCase()),
  )
  const song = visible.includes(selected) ? selected : (visible[0] ?? selected)
  const favorite = favorites.includes(song.id)
  const [manualPage, setPage] = useState<number | null>(null)
  const pages = Math.ceil(visible.length / pageSize)
  const selectedPage = Math.floor(visible.indexOf(song) / pageSize)
  const page = Math.max(0, Math.min(manualPage ?? selectedPage, pages - 1))
  const slice = visible.slice(page * pageSize, (page + 1) * pageSize)

  function pick(next: Track) {
    audio.current?.pause()
    setError('')
    if (!visible.includes(next)) {
      showSaved(false)
      setLevel(0)
      search('')
    }
    setPage(null)
    select(next)
    top.current?.scrollIntoView({ behavior: 'smooth' })
  }

  function toggle() {
    localStorage.setItem('fav-' + song.id, favorite ? '0' : '1')
    setFavorites(favorite ? favorites.filter((id) => id !== song.id) : [...favorites, song.id])
  }

  function start(initial: 'choose' | 'phone') {
    scroll.current = window.scrollY
    audio.current?.pause()
    select(song)
    setMode(initial)
  }

  useEffect(() => {
    const url = new URL(location.href)
    if (song.id === 1) url.searchParams.delete('song')
    else url.searchParams.set('song', String(song.id))
    history.replaceState(history.state, '', url)
  }, [song])
  useEffect(() => {
    if (mode === null) window.scrollTo(0, scroll.current)
  }, [mode])

  if (mode) {
    const next =
      visible.length > 1 ? visible[(visible.indexOf(song) + 1) % visible.length] : undefined
    return (
      <Session
        initial={mode}
        track={song}
        nextTrack={next}
        select={pick}
        exit={() => setMode(null)}
      />
    )
  }
  const record = personalBest(song)
  return (
    <main className="library" ref={top}>
      <header>
        <Logo />
        <nav>
          <button
            className={!saved ? 'chosen' : ''}
            onClick={() => {
              showSaved(false)
              setPage(null)
            }}
          >
            舞曲库
          </button>
          <button
            className={saved ? 'chosen' : ''}
            onClick={() => {
              showSaved(true)
              setPage(null)
            }}
          >
            我的收藏
          </button>
        </nav>
        <div className="right">
          <button
            className="circle"
            aria-label="玩法说明"
            onClick={() => modal.current?.showModal()}
          >
            <CircleHelp />
          </button>
          <button className="secondary" onClick={() => start('phone')}>
            <MonitorSmartphone />
            手机配对
          </button>
        </div>
      </header>
      <section className="hero" style={{ backgroundImage: 'url(' + artwork(song) + ')' }}>
        <div className="hero-copy">
          <div className="kicker">
            <Sparkles fill="currentColor" />
            {song.genre}
          </div>
          <h1 key={song.id}>
            {song.title.split(' ').map((line, i) => (
              <span key={i}>{line} </span>
            ))}
          </h1>
          <div className="facts">
            <Difficulty level={song.level} />
            <span>
              <AudioLines />
              {Math.round(song.bpm)} BPM
            </span>
            <span>
              <Clock3 />
              {clock(song.duration)}
            </span>
          </div>
          <div className="actions">
            <button className="primary" onClick={() => start('choose')}>
              <Play fill="currentColor" />
              开始跳舞
            </button>
            <button
              className="secondary"
              onClick={() => {
                const player = audio.current!
                if (listening) player.pause()
                else {
                  setError('')
                  player.volume = song.volume
                  playMusic(player, !player.paused).catch((e) => {
                    if (e.name !== 'AbortError') setError('试听加载失败，请检查网络后重试')
                  })
                }
              }}
            >
              {listening ? <Pause /> : <AudioLines />}
              {listening ? '暂停' : '试听'}
            </button>
            <button
              className={'circle love' + (favorite ? ' saved' : '')}
              onClick={toggle}
              aria-label={favorite ? '取消收藏' : '收藏'}
            >
              <Heart fill={favorite ? 'currentColor' : 'none'} />
            </button>
          </div>
          {error && <p role="alert">{error}</p>}
          <audio
            preload="none"
            ref={audio}
            src={music(song)}
            onPlaying={() => listen(true)}
            onPause={() => listen(false)}
            onEmptied={() => listen(false)}
          />
        </div>
        {record > 0 && (
          <div className="record">
            <Zap fill="currentColor" />
            个人最佳 {record} · {record === best(song, 'strict') ? '严格' : '宽松'}
          </div>
        )}
      </section>
      <section className="shelf">
        <div className="bar">
          <h2>
            {saved ? '我的收藏' : '全部舞曲'} <small>{visible.length}</small>
          </h2>
          <label className="search">
            <Search />
            <input
              type="search"
              aria-label="搜索舞曲"
              placeholder="搜索歌名、曲风"
              value={query}
              onChange={(e) => {
                search(e.target.value)
                setPage(null)
              }}
            />
          </label>
          <label className="filter">
            <select
              aria-label="难度"
              value={level}
              onChange={(e) => {
                setLevel(+e.target.value)
                setPage(null)
              }}
            >
              {levels.map((label, i) => (
                <option value={i} key={i}>
                  {label}
                </option>
              ))}
            </select>
            <ChevronDown />
          </label>
          {visible.length > 1 && (
            <button
              className="circle"
              aria-label="随机选曲"
              onClick={() => {
                const pool = visible.filter((s) => s.id !== song.id)
                pick(pool[Math.floor(Math.random() * pool.length)])
              }}
            >
              <Shuffle />
            </button>
          )}
          {pages > 1 && <Pager {...{ page, pages, setPage }} />}
        </div>
        {visible.length === 0 && (
          <div className="nothing">
            <Bookmark />
            {saved && !favorites.length ? '点亮歌曲旁的爱心，就会收藏在这里。' : '没有找到舞曲'}
            <button
              className="text"
              onClick={() => {
                showSaved(false)
                setLevel(0)
                search('')
                setPage(null)
              }}
            >
              查看全部
            </button>
          </div>
        )}
        <div className="grid">
          {slice.map((s) => (
            <button
              className={'tile' + (s === song ? ' selected' : '')}
              key={s.id}
              onClick={() => pick(s)}
              aria-pressed={s === song}
            >
              <div className="cover">
                <img src={artwork(s)} alt="" loading="lazy" />
                {s === song && (
                  <b>
                    <AudioLines size={16} />
                  </b>
                )}
                <TileBest song={s} />
                <time>{clock(s.duration)}</time>
              </div>
              <strong>
                {s.title}
                {favorites.includes(s.id) && <Heart size={15} fill="currentColor" />}
              </strong>
              <div className="detail">
                {s.genre}
                <Difficulty level={s.level} />
              </div>
            </button>
          ))}
        </div>
        {pages > 1 && (
          <div className="bottom">
            <Pager {...{ page, pages, setPage }} />
          </div>
        )}
      </section>
      <dialog ref={modal}>
        <button className="circle close" onClick={() => modal.current?.close()} aria-label="关闭">
          <X />
        </button>
        <div className="kicker">
          <Zap /> HOW TO PLAY
        </div>
        <h2>像照镜子一样跟着跳</h2>
        <p>领舞往屏幕左边伸手，你也伸左手。看下一个动作的图标，外圈收拢时摆到位。</p>
        <p>
          左右手臂各占 30%，左右腿各占 15%，躯干占
          10%。默认宽松，动作方向大致正确、跟上节拍就能得分。严格模式更看重角度和时间。出框的部位不计分。
        </p>
        <p>
          默认自动判断开场人数。一人跳可选「单人」，两人跳可选「双人」锁定人数。
          双人共用一个镜头，镜像左侧是 P1，右侧是 P2。分开站，尽量避免交叉遮挡。
          各自计分和复盘，双人成绩不写入单人纪录。
        </p>
        <p>
          使用电脑摄像头，或在大屏点「手机配对」，用同一 Wi-Fi
          下的手机扫码。请留好活动空间，确保双手和双脚都入镜。
        </p>
        <p>
          跟跳时可点右上角的小窗图标或按 M 查看自己。手机配对时先在手机上开启大屏预览。
          隐藏小窗后照常评分。
        </p>
        <p>人脸只提示朝向。空格暂停，Esc 返回。结束后可对照动作复盘，选中一拍放慢练习。</p>
        <button className="primary" onClick={() => modal.current?.close()}>
          去选歌
          <ArrowDown />
        </button>
        <div className="setup-actions">
          <Diagnostics />
          <a className="credits" href="/vision/credits.txt" target="_blank" rel="noreferrer">
            软件与字体许可
          </a>
        </div>
      </dialog>
    </main>
  )
}

function Pager({
  page,
  pages,
  setPage,
}: {
  page: number
  pages: number
  setPage: (n: number) => void
}) {
  return (
    <div className="pager">
      <button
        className="circle"
        aria-label="上一页"
        disabled={!page}
        onClick={() => setPage(page - 1)}
      >
        <ChevronLeft />
      </button>
      <span>
        {page + 1} / {pages}
      </span>
      <button
        className="circle"
        aria-label="下一页"
        disabled={page + 1 === pages}
        onClick={() => setPage(page + 1)}
      >
        <ChevronRight />
      </button>
    </div>
  )
}
