import { detector, ModelDownloadError } from './detector'

const ready = detector()
ready.then(
  () => self.postMessage('ready'),
  (e) => {
    console.error(e.message, e.stack)
    self.postMessage({
      error: e instanceof ModelDownloadError ? e.message : '动作识别启动失败，请重试或更新浏览器',
    })
  },
)
self.onmessage = async ({ data }) => {
  const detect = await ready
  await detect(data.image, data.time, data.mode ?? 'solo')
    .then(
      ([frame, partner]) => self.postMessage({ frame, partner, time: data.time }),
      () => self.postMessage({ error: '动作识别中断，请重试' }),
    )
    .finally(() => data.image.close())
}
