import { detector } from './detector'

const ready = detector()
ready.then(
  () => self.postMessage('ready'),
  (e) => {
    console.error(e.message, e.stack)
    self.postMessage('error')
  },
)
self.onmessage = async ({ data }) => {
  const detect = await ready
  const frame = detect(data.image, data.time)
  data.image.close()
  self.postMessage({ frame, time: data.time })
}
