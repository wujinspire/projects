import { t } from './i18n'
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
    status(
      t(
        'Use a recent browser over HTTPS or localhost.',
        '请用新版浏览器，通过 HTTPS 或 localhost 打开',
      ),
      true,
    )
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
  function watch(
    ms: number,
    message = t(
      'Camera signal lost. Check the preview or reconnect.',
      '摄像头信号中断，请检查画面或重新连接',
    ),
  ) {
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
      () =>
        fail(t('Camera feed unavailable. Reconnect to try again.', '无法读取摄像头，请重新连接')),
    )
  }
  async function open(media: MediaStream) {
    stream = media
    if (stopped) return stop()
    stream.getVideoTracks()[0].onended = () =>
      fail(t('Camera disconnected. Please reconnect.', '摄像头已断开，请重新连接'))
    video.srcObject = media
    status(t('Waiting for video…', '正在等待摄像头画面…'))
    watch(6000)
    await video.play()
    clearTimeout(timeout)
    if (stopped) return
    if (!capture) return status('')
    startDetection(!navigator.maxTouchPoints)
  }
  function startDetection(gpu: boolean) {
    status(
      gpu
        ? t('Loading motion tracking…', '正在加载动作识别…')
        : t('Loading motion tracking in compatibility mode…', '正在加载动作识别（兼容模式）…'),
    )
    watch(
      20_000,
      t(
        'Tracking is taking a while to load. Wait or try again.',
        '动作识别加载较慢，可继续等待或重试',
      ),
    )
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
    engine.onerror = () =>
      retry(
        t(
          'Tracking failed to start. Try again or update your browser.',
          '识别引擎启动失败，请重试或更新浏览器',
        ),
      )
    engine.onmessage = ({ data }) => {
      if (engine !== worker) return
      if (data.download) {
        const name =
          data.download === 'model' ? t('Pose model', '动作模型') : t('Tracking engine', '识别引擎')
        const reason = data.status
          ? 'HTTP ' + data.status
          : t('check your connection', '请检查网络')
        return detectionFailed(
          t(
            `${name} download failed (${reason}). Try again.`,
            `${name}下载失败（${reason}），请重试`,
          ),
        )
      }
      if (data.error === 'tracking')
        return retry(t('Tracking interrupted. Try again.', '动作识别中断，请重试'))
      if (data.error)
        return retry(
          t(
            'Motion tracking failed. Try again or update your browser.',
            '动作识别启动失败，请重试或更新浏览器',
          ),
        )
      if (data === 'ready') {
        status(t('Looking for movement…', '正在识别动作…'))
        clearTimeout(timeout)
        timeout = window.setTimeout(
          () => retry(t('Tracking timed out. Please reconnect.', '首次识别超时，请重新连接')),
          6000,
        )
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

  status(t('Allow camera access to continue…', '请允许使用摄像头…'))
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
    .catch(() =>
      fail(
        t(
          'Can’t open the camera. Check permissions and close other apps using it.',
          '无法打开摄像头，请检查权限或关闭占用它的应用',
        ),
      ),
    )
  return stop
}
