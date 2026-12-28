import { signalTimeoutMs } from './score'
import type { PlayerMode, Players } from './score'

export type Capture = (players: Players, latency: number) => void

export function nextCapture(time: number, due: number, mode?: PlayerMode) {
  if (time + 0.001 < due) return
  const interval = 1 / (mode === 'auto' ? 12 : 24)
  // Keep the cadence across uneven frame intervals without catching up on a stalled stream.
  return Math.max(due + interval, time + interval / 4)
}

export function frameSize(width: number, height: number) {
  const scale = 1280 / Math.max(width, height)
  if (scale >= 1) return
  return {
    resizeWidth: Math.round(width * scale),
    resizeHeight: Math.round(height * scale),
    resizeQuality: 'low' as const,
  }
}

export function camera(
  video: HTMLVideoElement,
  status: (message: string, retryable?: boolean) => void,
  capture?: Capture,
  deviceId?: string,
  mode?: () => PlayerMode,
  photos?: () => boolean,
) {
  if (!navigator.mediaDevices?.getUserMedia || (capture && !window.OffscreenCanvas)) {
    status('请用新版浏览器，通过 HTTPS 或 localhost 打开', true)
    return () => {}
  }
  let stopped = false
  let stream: MediaStream | undefined
  let worker: Worker | undefined
  let raf = 0
  let busy = false
  let due = 0
  let waiting = true
  let timeout = 0
  function watch(ms: number, message = '摄像头信号中断，请检查画面或重新连接') {
    clearTimeout(timeout)
    timeout = window.setTimeout(() => {
      waiting = true
      status(message, true)
    }, ms)
  }
  function stopDetection() {
    clearTimeout(timeout)
    worker?.terminate()
    worker = undefined
    cancelAnimationFrame(raf)
  }
  function stop() {
    stopped = true
    stopDetection()
    stream?.getTracks().forEach((t) => t.stop())
    if (video.srcObject === stream) video.srcObject = null
  }
  function fail(message: string) {
    if (stopped) return
    stop()
    status(message, true)
  }
  function detectionFailed(message: string) {
    if (stopped) return
    stopDetection()
    status(message, true)
  }
  function tick() {
    if (stopped || !worker) return
    const detector = worker
    raf = requestAnimationFrame(tick)
    if (busy || document.hidden || video.readyState < 2) return
    const current = mode?.()
    const next = nextCapture(video.currentTime, due, current)
    if (next === undefined) return
    due = next
    busy = true
    const time = performance.now()
    const size = frameSize(video.videoWidth, video.videoHeight)
    createImageBitmap(video, size).then(
      (image) => {
        if (worker !== detector) image.close()
        else detector.postMessage({ image, time, mode: current, photos: photos?.() }, [image])
      },
      () => fail('无法读取摄像头，请重新连接'),
    )
  }
  async function open(media: MediaStream) {
    stream = media
    if (stopped) return stop()
    stream.getVideoTracks()[0].onended = () => fail('摄像头已断开，请重新连接')
    video.srcObject = media
    status('正在等待摄像头画面…')
    watch(6000)
    await video.play()
    clearTimeout(timeout)
    if (stopped) return
    if (!capture) return status('')
    startDetection(!navigator.maxTouchPoints)
  }
  function startDetection(gpu: boolean) {
    status(gpu ? '正在加载动作识别…' : '正在加载动作识别（兼容模式）…')
    watch(20_000, '动作识别加载较慢，可继续等待或重试')
    const engine = new Worker(new URL('./camera.worker.ts', import.meta.url), { type: 'module' })
    worker = engine
    const retry = (message: string) => {
      if (worker !== engine) return
      if (!gpu) return detectionFailed(message)
      stopDetection()
      busy = false
      waiting = true
      startDetection(false)
    }
    engine.onerror = () => retry('识别引擎启动失败，请重试或更新浏览器')
    engine.onmessage = ({ data }) => {
      if (engine !== worker) return
      if (data.download) return detectionFailed(data.error)
      if (data.error) return retry(data.error)
      if (data === 'ready') {
        status('正在识别动作…')
        clearTimeout(timeout)
        timeout = window.setTimeout(() => retry('首次识别超时，请重新连接'), 6000)
        tick()
        return
      }
      busy = false
      if (waiting) {
        waiting = false
        status('')
      }
      watch(signalTimeoutMs)
      capture?.([data.frame, data.partner], performance.now() - data.time)
    }
    engine.postMessage({ gpu })
  }

  status('请允许使用摄像头…')
  navigator.mediaDevices
    .getUserMedia({
      audio: false,
      video: {
        ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: 'user' }),
        width: { ideal: 960 },
        height: { ideal: 720 },
        frameRate: { ideal: 24 },
      },
    })
    .then(open)
    .catch(() => fail('无法打开摄像头，请检查权限或关闭占用它的应用'))
  return stop
}
