import { detector, ModelDownloadError } from './detector'

self.onmessage = ({ data }) => {
  detector(data.gpu).then(
    (detect) => {
      self.onmessage = ({ data }) => {
        detect(data.image, data.time, data.mode ?? 'solo', data.photos)
          .then(
            ([frame, partner]) => self.postMessage({ frame, partner, time: data.time }),
            () => self.postMessage({ error: '动作识别中断，请重试' }),
          )
          .finally(() => data.image.close())
      }
      self.postMessage('ready')
    },
    (e) => {
      const download = e instanceof ModelDownloadError
      self.postMessage({
        download,
        error: download ? e.message : '动作识别启动失败，请重试或更新浏览器',
      })
    },
  )
}
