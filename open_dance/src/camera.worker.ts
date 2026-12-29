import { detector, ModelDownloadError } from './detector'

self.onmessage = ({ data }) => {
  detector(data.gpu).then(
    (detect) => {
      self.onmessage = ({ data }) => {
        detect(data.image, data.time, data.mode ?? 'solo', data.photos)
          .then(
            ([frame, partner]) => self.postMessage({ frame, partner, time: data.time }),
            () => self.postMessage({ error: 'tracking' }),
          )
          .finally(() => data.image.close())
      }
      self.postMessage('ready')
    },
    (e) => {
      if (e instanceof ModelDownloadError)
        self.postMessage({ error: e.message, download: e.asset, status: e.status })
      else self.postMessage({ error: 'startup' })
    },
  )
}
