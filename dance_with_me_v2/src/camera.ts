import type { Frame } from './score'

export type Capture = (frame: Frame, latency: number) => void

export function camera(
  video: HTMLVideoElement,
  status: (message: string) => void,
  capture?: Capture,
) {
  if (!navigator.mediaDevices?.getUserMedia || (capture && !window.OffscreenCanvas)) {
    status('请用新版浏览器，通过 HTTPS 或 localhost 打开')
    return () => {}
  }
  let stopped = false
  let stream: MediaStream | undefined
  let worker: Worker | undefined
  let raf = 0
  let busy = false
  let last = -1
  function stop() {
    stopped = true
    stream?.getTracks().forEach((t) => t.stop())
    if (video.srcObject === stream) video.srcObject = null
    worker?.terminate()
    cancelAnimationFrame(raf)
  }
  function fail(message: string) {
    if (stopped) return
    stop()
    status(message)
  }
  function tick() {
    if (stopped) return
    raf = requestAnimationFrame(tick)
    if (busy || video.readyState < 2 || video.currentTime - last < 0.045) return
    last = video.currentTime
    busy = true
    const time = performance.now()
    createImageBitmap(video).then(
      (image) => {
        if (stopped) image.close()
        else worker!.postMessage({ image, time }, [image])
      },
      () => fail('无法读取摄像头，请重新连接'),
    )
  }
  async function open(media: MediaStream) {
    stream = media
    if (stopped) return stop()
    stream.getVideoTracks()[0].onended = () => fail('摄像头已断开，请重新连接')
    video.srcObject = media
    await video.play()
    if (stopped) return
    if (!capture) return status('')
    status('正在加载动作识别…')
    worker = new Worker(new URL('./camera.worker.ts', import.meta.url), { type: 'module' })
    worker.onerror = () => fail('视觉模型出错，请用新版浏览器重试')
    worker.onmessage = ({ data }) => {
      if (data === 'error') return fail('模型加载失败，请检查网络后重试')
      if (data === 'ready') {
        status('')
        tick()
        return
      }
      busy = false
      capture(data.frame, performance.now() - data.time)
    }
  }

  status('请允许使用摄像头…')
  navigator.mediaDevices
    .getUserMedia({
      audio: false,
      video: { facingMode: 'user', width: { ideal: 960 }, height: { ideal: 720 } },
    })
    .then(open)
    .catch(() => fail('无法打开摄像头，请检查权限或关闭占用它的应用'))
  return stop
}
