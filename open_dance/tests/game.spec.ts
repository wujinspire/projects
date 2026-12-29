import { readFileSync } from 'node:fs'

import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'

import { chart } from '../src/dance'
import { pastWindow } from '../src/score'
import songs from '../src/tracks.json' with { type: 'json' }

const button = (page: Page, name: string | RegExp) =>
  page.getByRole('button', { name, exact: true })
const player = (page: Page) => page.locator('audio')
const modelLoad = { timeout: 45_000 }

async function finishSong(page: Page) {
  await expect
    .poll(() => player(page).evaluate((a: HTMLAudioElement) => a.duration))
    .toBeGreaterThan(1)
  await player(page).evaluate((audio: HTMLAudioElement) => {
    audio.currentTime = audio.duration - 1
  })
}

async function mockCamera(page: Page) {
  const photo = readFileSync('.studio/pose.jpg').toString('base64')
  await page.evaluate(async (src) => {
    const image = new Image()
    image.src = src
    await image.decode()
    const canvas = document.createElement('canvas')
    canvas.width = 960
    canvas.height = 640
    const context = canvas.getContext('2d')!
    navigator.mediaDevices.getUserMedia = async () => {
      function draw() {
        if (document.body.dataset.covered) context.fillRect(0, 0, 960, 640)
        else if (document.querySelector('.playing')) context.drawImage(image, 0, 0, 960, 640)
        else context.drawImage(image, 382, 183, 240, 160, 0, 0, 960, 640)
        requestAnimationFrame(draw)
      }
      draw()
      return canvas.captureStream(20)
    }
  }, 'data:image/jpeg;base64,' + photo)
}

async function mockTwoCameras(page: Page) {
  await page.evaluate(() => {
    const media = navigator.mediaDevices
    const open = media.getUserMedia.bind(media)
    media.enumerateDevices = async () =>
      ['front', 'rear'].map((deviceId) => ({
        deviceId,
        groupId: '',
        kind: 'videoinput' as const,
        label: deviceId,
        toJSON: () => ({}),
      }))
    media.getUserMedia = async (options) => {
      const video = options?.video as MediaTrackConstraints
      const deviceId = (video.deviceId as { exact: string })?.exact || 'front'
      const stream = await open({ video: true, audio: false })
      stream.getVideoTracks()[0].getSettings = () => ({ deviceId })
      return stream
    }
  })
}

async function switchCamera(page: Page, device: string) {
  const video = page.locator('video')
  const old = await video.evaluateHandle(
    (v: HTMLVideoElement) => (v.srcObject as MediaStream).getVideoTracks()[0],
  )
  await page.getByRole('combobox', { name: '选择摄像头' }).selectOption(device)
  await expect.poll(() => old.evaluate((track) => track.readyState)).toBe('ended')
  await expect
    .poll(() =>
      video.evaluate(
        (v: HTMLVideoElement) =>
          (v.srcObject as MediaStream | null)?.getVideoTracks()[0].getSettings().deviceId,
      ),
    )
    .toBe(device)
}

async function startCamera(page: Page) {
  await expect(page.getByText('人体已识别')).toBeVisible(modelLoad)
  await expect(page.getByText(/已检测到人脸|正面入镜/)).toBeVisible()
  await button(page, '开始跟跳').click()
}

async function expectScore(page: Page) {
  await expect(page.locator('.total')).toHaveText(/^[0-9]*[1-9][0-9]*$/)
}

const currentTime = (page: Page) =>
  player(page).evaluate((audio: HTMLAudioElement) => audio.currentTime)

async function checkMirrorPosition(page: Page) {
  const window = page.locator('.self-view')
  await expect(window).toBeInViewport({ ratio: 1 })
  const overlaps = await window.evaluate((element) => {
    const box = element.getBoundingClientRect()
    const avoid =
      '.dancer, .total, .breakdown, .verdict, .verdict > *, .target, .next, .hud, ' +
      '.progress, .warning, .count, .drill-controls, .drill-check'
    return [...document.querySelectorAll(avoid)]
      .filter((node) => {
        const rect = node.getBoundingClientRect()
        return (
          Math.min(box.right, rect.right) - Math.max(box.left, rect.left) > 1 &&
          Math.min(box.bottom, rect.bottom) - Math.max(box.top, rect.top) > 1
        )
      })
      .map((node) => node.className)
  })
  expect(overlaps).toEqual([])
}

test.beforeEach(async ({ page }) => {
  await page.goto('/cn')
  await expect(button(page, '开始跳舞')).toBeVisible()
})

test('Preview, save and remove a favorite across reloads', async ({ page }) => {
  await expect(page).toHaveTitle('Open Dance')
  await expect(page.locator('.logo')).toHaveText('Open Dance')
  await button(page, '试听').click()
  await expect(button(page, '暂停')).toBeVisible()
  await button(page, '暂停').click()
  await expect(player(page)).toHaveJSProperty('paused', true)
  await button(page, '收藏').click()
  await page.reload()
  await button(page, '我的收藏').click()
  await expect(page.locator('.tile[aria-pressed=true]')).toHaveCount(1)
  await button(page, '取消收藏').click()
  await expect(page.locator('.tile[aria-pressed]')).toHaveCount(0)
})

test('Retrying after a music outage recovers the preview and the full player', async ({ page }) => {
  let offline = true
  await page.route('**/music/01.mp3*', (route) =>
    offline ? route.fulfill({ status: 503 }) : route.continue(),
  )
  await button(page, '试听').click()
  await expect(page.getByRole('alert')).toContainText('试听加载失败')
  offline = false
  await button(page, '试听').click()
  await expect.poll(() => currentTime(page)).toBeGreaterThan(0.1)
  await expect(page.getByRole('alert')).toHaveCount(0)
  offline = true
  await button(page, '开始跳舞').click()
  await button(page, '自由练习').click()
  await expect(page.getByRole('alert')).toContainText('音乐')
  offline = false
  await button(page, '继续').click()
  await expect.poll(() => currentTime(page)).toBeGreaterThan(0.1)
  await expect(page.getByRole('alert')).toHaveCount(0)
})

test('A stalled first audio request retries without another tap or a speed reset', async ({
  page,
}) => {
  let requests = 0
  let release!: () => void
  const stalled = new Promise<void>((resolve) => {
    release = resolve
  })
  await page.route('**/music/01.mp3*', async (route) => {
    if (++requests === 1) {
      await stalled
      return route.abort()
    }
    release()
    return route.continue()
  })
  await button(page, '开始跳舞').click()
  await button(page, '自由练习').click()
  await expect(page.getByText('正在加载音乐…')).toBeVisible()
  await button(page, '0.5×').click()
  await expect.poll(() => currentTime(page)).toBeGreaterThan(0.1)
  expect(requests).toBeGreaterThan(1)
  await expect(player(page)).toHaveJSProperty('playbackRate', 0.5)
  await expect(page.getByRole('alert')).toHaveCount(0)
})

async function stallSong(page: Page, delay = 0) {
  const data = readFileSync('public/music/01.mp3')
  const chunk = data.subarray(0, 172_000)
  let resume!: () => void
  const stalled = new Promise<void>((resolve) => {
    resume = resolve
  })
  let online = false
  await page.route('**/music/01.mp3*', async (route) => {
    if (online) {
      if (!delay) return route.continue()
      await new Promise((resolve) => setTimeout(resolve, delay))
    } else if (route.request().headers().range !== 'bytes=0-') {
      await stalled
      return route.abort()
    }
    const body = online ? data : chunk
    return route.fulfill({
      status: 206,
      headers: {
        'Content-Range': 'bytes 0-' + (body.length - 1) + '/' + data.length,
        'Accept-Ranges': 'bytes',
        'Content-Type': 'audio/mpeg',
      },
      body,
    })
  })
  return async () => {
    online = true
    await button(page, '继续').click()
    resume()
  }
}

async function stalledCombo(page: Page) {
  await expect(page.getByText('音乐缓冲中…')).toBeVisible()
  // Browsers stop at different decoder boundaries for the same partial response.
  const time = await currentTime(page)
  const count = chart(songs[0]).filter((cue) => pastWindow(time, cue)).length
  expect(count).toBeGreaterThanOrEqual(2)
  return count
}

test('A stalled song resumes at the same beat with its score intact', async ({ page }) => {
  const reconnect = await stallSong(page)
  await button(page, '开始跳舞').click()
  await button(page, '模拟跟跳').click()
  await expectScore(page)
  const score = page.locator('.total')
  const count = await stalledCombo(page)
  await expect(page.getByText(count + ' 连击')).toBeVisible()
  const points = await score.innerText()
  await expect(page.getByRole('alert')).toContainText('音乐加载中断')
  const before = await currentTime(page)
  expect(before).toBeGreaterThan(5)
  await reconnect()
  await expect.poll(() => currentTime(page)).toBeGreaterThan(before + 0.1)
  await expect(page.getByText(count + 1 + ' 连击')).toBeVisible()
  expect(Number(await score.innerText())).toBeGreaterThan(Number(points))
})

test('Both scores and combos survive a slow music reconnect', async ({ page }) => {
  const reconnect = await stallSong(page, 10_200)
  await button(page, '开始跳舞').click()
  await button(page, '双人').click()
  await button(page, '双人模拟').click()
  const scores = page.locator('.player-score .total')
  const combos = page.locator('.player-line strong')
  const count = await stalledCombo(page)
  const streaks = [count + ' 连击', count + ' 连击']
  await expect(combos).toHaveText(streaks)
  const points = await scores.allInnerTexts()
  await expect(page.getByRole('alert')).toContainText('音乐加载中断')
  const before = await currentTime(page)
  await reconnect()
  await expect(page.getByText('音乐缓冲中…')).toBeVisible()
  await expect(scores).toHaveText(points)
  await expect(combos).toHaveText(streaks)
  await expect(page.getByText('音乐缓冲中…')).toHaveCount(0)
  await expect.poll(() => currentTime(page)).toBeGreaterThan(before + 0.1)
  await expect(combos).toHaveText([count + 2 + ' 连击', count + 2 + ' 连击'])
  const after = await scores.allInnerTexts()
  expect(after).toHaveLength(2)
  expect(after.every((score, i) => Number(score) > Number(points[i]))).toBe(true)
})

test('A song link selects the right page and next follows the filtered list', async ({ page }) => {
  const hero = page.getByRole('heading', { level: 1 })
  await page.goto('/cn?song=60')
  await expect(hero).toHaveText('Supercharged')
  await expect(page.locator('.tile.selected')).toContainText('Supercharged')
  await page.getByRole('combobox', { name: '难度' }).selectOption('3')
  await expect(page.locator('.tile.selected')).toContainText('Supercharged')
  await button(page, '收藏').click()
  await page.goto('/cn?song=3')
  await button(page, '收藏').click()
  await button(page, '我的收藏').click()
  await expect(page.locator('.tile')).toHaveCount(2)
  await button(page, '开始跳舞').click()
  await button(page, '自由练习').click()
  await finishSong(page)
  await button(page, /下一首 · Supercharged/).click()
  await expect(page).toHaveURL(/\?song=60$/)
  await button(page, '自由练习').click()
  await finishSong(page)
  await button(page, /下一首 · Mango Bay/).click()
  await button(page, '返回').click()
  await button(page, '舞曲库').click()
  await page.getByRole('searchbox').fill('Beat Box')
  await expect(hero).toHaveText('Beat Box')
  await expect(page).toHaveURL(/\?song=5$/)
  await button(page, '开始跳舞').click()
  await button(page, '自由练习').click()
  await finishSong(page)
  await expect(button(page, '返回曲库')).toBeVisible()
  await expect(button(page, /下一首/)).toHaveCount(0)
  await button(page, '返回曲库').click()
  await page.reload()
  await expect(hero).toHaveText('Beat Box')
  await page.getByRole('combobox', { name: '难度' }).selectOption('1')
  await expect(hero).toHaveText('Sunset Rush')
  await button(page, '开始跳舞').click()
  await button(page, '自由练习').click()
  await finishSong(page)
  await expect(button(page, /下一首 · Mango Bay/)).toBeVisible()
})

async function expectCanvasCoach(page: Page) {
  const floor = page.locator('.dancer canvas').first()
  await expect
    .poll(() =>
      floor.evaluate((canvas: HTMLCanvasElement) => {
        const ctx = canvas.getContext('2d')!
        const w = canvas.width
        const h = Math.floor(canvas.height * 0.7)
        const data = ctx.getImageData(0, 0, w, h).data
        let pixels = 0
        for (let i = 3; i < data.length; i += 64) if (data[i] > 128) pixels++
        return pixels
      }),
    )
    .toBeGreaterThan(100)
}

test('Losing the 3D context keeps the coach visible and the score running', async ({ page }) => {
  await button(page, '开始跳舞').click()
  await button(page, '模拟跟跳').click()
  const model = page.locator('.dancer canvas + canvas')
  await expect(model).toBeVisible()
  const glError = await model.evaluate((canvas: HTMLCanvasElement) => {
    const gl = canvas.getContext('webgl2')!
    const error = gl.getError()
    gl.getExtension('WEBGL_lose_context')!.loseContext()
    return error
  })
  expect(glError).toBe(0)
  await expectCanvasCoach(page)
  await expectScore(page)
})

test('Practice works on a device without WebGL 2', async ({ page }) => {
  await page.evaluate(() => {
    const proto = HTMLCanvasElement.prototype
    const get = proto.getContext
    proto.getContext = function (this: HTMLCanvasElement, kind: string, options?: unknown) {
      return kind === 'webgl2' ? null : Reflect.apply(get, this, [kind, options])
    } as typeof get
  })
  await button(page, '开始跳舞').click()
  await button(page, '自由练习').click()
  await expect.poll(() => currentTime(page)).toBeGreaterThan(0.5)
  await expect(page.locator('.dancer canvas')).toHaveCount(1)
  await expectCanvasCoach(page)
})

test('Simulated play scores in sync and never records a personal best', async ({ page }) => {
  const fullSong = process.env.E2E_FULL === '1'
  if (fullSong) test.setTimeout(150_000)
  await button(page, '开始跳舞').click()
  await button(page, '模拟跟跳').click()
  await expect(page.getByLabel('领舞')).toBeVisible()
  await expectScore(page)
  await button(page, '暂停').click()
  await expect(player(page)).toHaveJSProperty('paused', true)
  await button(page, '继续').click()
  await expect(player(page)).toHaveJSProperty('paused', false)
  if (!fullSong) await finishSong(page)
  await expect(page.getByText(/模拟成绩/)).toBeVisible({ timeout: fullSong ? 120_000 : 15_000 })
  if (fullSong) {
    await expect(page.locator('.final-score')).toHaveText(/^10,?000/)
    await expect(page.getByText(/完美动作/)).toHaveText(/(\d+)\s*\/\s*\1$/)
  }
  await button(page, '动作复盘').click()
  const review = page.getByRole('dialog', { name: '动作复盘' })
  await expect(review).toBeVisible()
  await review.getByRole('slider').press('Home')
  await expect(review.getByRole('heading')).toHaveText('双臂平展')
  await expect(review.getByText('目标动作')).toBeVisible()
  await expect(review.getByText('模拟动作')).toBeVisible()
  await expect(review.locator('.timeline i')).toHaveCount(chart(songs[0]).length)
  await expect(review.getByRole('slider')).toHaveAttribute('aria-valuetext', /第 1 个，双臂平展/)
  await expect(review.locator('canvas')).toHaveCount(2)
  await expect(review.locator('.factors')).toContainText('节拍 × 100%')
  await button(page, '下个动作').click()
  await expect(review.getByRole('heading')).toHaveText('屈肘亮相')
  await expect(review.getByRole('slider')).toHaveAttribute('aria-valuetext', /第 2 个，屈肘亮相/)
  await review.getByRole('slider').press('End')
  await expect(button(page, '下个动作')).toBeDisabled()
  await page.keyboard.press('Escape')
  await expect(review).toBeHidden()
  expect(await page.evaluate(() => localStorage.getItem('best-1'))).toBeNull()
  await button(page, /下一首/).click()
  await expect(button(page, '模拟跟跳')).toBeVisible()
  await button(page, '返回').click()
  await expect(page.getByText(/个人最佳/)).toHaveCount(0)
})

test('Review drills loop the selected passage and leave results intact', async ({ page }) => {
  await button(page, '开始跳舞').click()
  await button(page, '模拟跟跳').click()
  await expectScore(page)
  await finishSong(page)
  const score = await page.locator('.final-score').innerText()
  await button(page, '动作复盘').click()
  const slider = page.getByRole('slider')
  await slider.press('End')
  const selected = await slider.inputValue()
  const target = await page.getByRole('dialog').getByRole('heading').innerText()
  await button(page, '练这一段').click()
  const drill = page.getByRole('dialog', { name: '分段练习' })
  await expect(drill.locator('.song-title b')).toContainText(target)
  await expect(player(page)).toHaveJSProperty('playbackRate', 0.75)
  await expect(player(page)).toHaveJSProperty('paused', false)
  await expect(drill.locator('.total')).toHaveCount(0)
  await expect(drill.locator('.featured strong')).toHaveText(target)
  await expect(drill.getByText('第 2 遍')).toBeVisible()
  await button(page, '暂停').click()
  await expect(player(page)).toHaveJSProperty('paused', true)
  const paused = await currentTime(page)
  expect(paused).toBeGreaterThan(songs[0].duration - 10)
  await button(page, '0.5×').click()
  await expect(player(page)).toHaveJSProperty('playbackRate', 0.5)
  await expect(player(page)).toHaveJSProperty('currentTime', paused)
  await button(page, '1×').click()
  await button(page, '继续').click()
  await expect.poll(() => currentTime(page)).toBeGreaterThan(paused)
  await page.keyboard.press('Escape')
  await expect(slider).toHaveValue(selected)
  await expect(player(page)).toHaveJSProperty('paused', true)
  await slider.press('Home')
  await button(page, '练这一段').click()
  await expect.poll(() => currentTime(page)).toBeLessThan(6)
  await page.context().grantPermissions(['camera'])
  await expect(page.locator('.self-view')).toHaveCount(0)
  await page.keyboard.press('m')
  const video = drill.locator('video.mirror')
  await expect(video).toBeVisible()
  const track = await video.evaluateHandle(
    (v: HTMLVideoElement) => (v.srcObject as MediaStream).getVideoTracks()[0],
  )
  await checkMirrorPosition(page)
  await button(page, '返回复盘').click()
  await expect.poll(() => track.evaluate((t) => t.readyState)).toBe('ended')
  await expect(slider).toHaveValue('1')
  await expect(player(page)).toHaveJSProperty('playbackRate', 1)
  await button(page, '关闭复盘').click()
  await expect(page.locator('.final-score')).toHaveText(score)
  await button(page, '再跳一次').click()
  await expect.poll(() => currentTime(page)).toBeLessThan(2)
  await expect(player(page)).toHaveJSProperty('playbackRate', 1)
})

test('Single-beat practice checks each loop independently and preserves the original score', async ({
  page,
}) => {
  test.setTimeout(100_000)
  await mockCamera(page)
  await button(page, '开始跳舞').click()
  await button(page, '模拟跟跳').click()
  await expectScore(page)
  await finishSong(page)
  const score = await page.locator('.final-score').innerText()
  await button(page, '动作复盘').click()
  await page.getByRole('slider').press('Home')
  await button(page, '练这一段').click()
  const drill = page.getByRole('dialog', { name: '分段练习' })
  await button(page, '单拍评分').click()
  const video = drill.locator('video')
  await expect(video).toBeVisible()
  const track = await video.evaluateHandle(
    (v: HTMLVideoElement) => (v.srcObject as MediaStream).getVideoTracks()[0],
  )
  const points = drill.locator('.drill-rating strong')
  const scored = /^[1-9]\d* \/ 100$/
  await expect(points).toHaveText(scored, modelLoad)
  await page.setViewportSize({ width: 320, height: 568 })
  await checkMirrorPosition(page)
  await button(page, '隐藏小窗').click()
  await expect(video).toHaveCSS('opacity', '0')
  await button(page, '1×').click()
  await page.evaluate(() => {
    document.body.dataset.covered = 'true'
  })
  await expect(points).toHaveText('0 / 100')
  await expect(drill.getByText('没有捕捉到动作')).toBeVisible()
  await button(page, '0.5×').click()
  await page.evaluate(() => {
    delete document.body.dataset.covered
  })
  await expect(points).toHaveText(scored, { timeout: 22_000 })
  await button(page, '停止评分').click()
  await expect.poll(() => track.evaluate((t) => t.readyState)).toBe('ended')
  await expect(points).toHaveCount(0)
  await button(page, '返回复盘').click()
  await button(page, '关闭复盘').click()
  await expect(page.locator('.final-score')).toHaveText(score)
  expect(await page.evaluate(() => localStorage.getItem('best-1'))).toBeNull()
})

test('Free practice releases the optional mirror and never loads pose detection', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['camera'])
  const vision: string[] = []
  page.on('request', (request) => {
    if (request.url().includes('/vision/')) vision.push(request.url())
  })
  await button(page, '开始跳舞').click()
  await button(page, '自由练习').click()
  const video = page.locator('video')
  await expect(video).toHaveJSProperty('srcObject', null)
  await button(page, '0.5×').click()
  await expect(player(page)).toHaveJSProperty('playbackRate', 0.5)
  const seek = page.getByRole('slider', { name: '练习进度' })
  await seek.fill('51')
  await expect.poll(() => currentTime(page)).toBeGreaterThanOrEqual(51)
  await seek.fill('40')
  await expect.poll(() => currentTime(page)).toBeLessThan(41)
  await expect.poll(() => currentTime(page)).toBeGreaterThanOrEqual(40)
  const previous = await currentTime(page)
  await button(page, '回退八拍').click()
  await expect.poll(async () => Number(await seek.inputValue())).toBeLessThan(previous - 3)
  expect(await currentTime(page)).toBeGreaterThan(previous - 4.5)
  await button(page, '开启练习摄像头').click()
  await expect(page.locator('.self-view video.mirror')).toBeVisible()
  await checkMirrorPosition(page)
  const track = await video.evaluateHandle(
    (v: HTMLVideoElement) => (v.srcObject as MediaStream).getVideoTracks()[0],
  )
  await button(page, '暂停').click()
  await button(page, '继续').click()
  await expect(button(page, '0.5×')).toHaveAttribute('aria-pressed', 'true')
  await expect.poll(() => track.evaluate((t) => t.readyState)).toBe('live')
  await page.keyboard.press('m')
  await expect.poll(() => track.evaluate((t) => t.readyState)).toBe('ended')
  await expect(video).toHaveJSProperty('srcObject', null)
  await page.keyboard.press('m')
  await expect(page.locator('.self-view video.mirror')).toBeVisible()
  await finishSong(page)
  await expect(page.getByText('练习完成')).toBeVisible()
  await expect(player(page)).toHaveJSProperty('playbackRate', 1)
  await expect(video).toHaveJSProperty('srcObject', null)
  await button(page, /下一首/).click()
  await expect(page.getByRole('heading', { name: 'Laser Loop' })).toBeVisible()
  await expect(button(page, '自由练习')).toBeVisible()
  await expect(video).toHaveJSProperty('srcObject', null)
  expect(vision).toEqual([])
})

test('Switching from camera setup to free practice keeps a working mirror', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['camera'])
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(page.getByText('人体已识别')).toBeVisible(modelLoad)
  await button(page, '先自由练习').click()
  const mirror = page.locator('.self-view video.mirror')
  await expect(mirror).toBeVisible()
  await expect
    .poll(() => mirror.evaluate((v: HTMLVideoElement) => v.currentTime))
    .toBeGreaterThan(0.5)
  await expect(page.locator('.total')).toHaveCount(0)
  await button(page, '关闭练习摄像头').click()
  await expect(page.locator('video')).toHaveJSProperty('srcObject', null)
})

test('Denying camera access still allows unscored practice', async ({ page, context }) => {
  await context.grantPermissions([])
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(page.getByText(/无法打开摄像头/)).toBeVisible()
  await button(page, '先自由练习').click()
  await expect(page.getByLabel('领舞')).toBeVisible()
  await button(page, '开启练习摄像头').click()
  await expect(page.getByText(/无法打开摄像头/)).toBeVisible()
  await button(page, '关闭练习摄像头').click()
  await expect(page.locator('.self-view')).toHaveCount(0)
  await expect(page.locator('.total')).toHaveCount(0)
  await expect(player(page)).toHaveJSProperty('paused', false)
  await finishSong(page)
  await expect(page.getByText('练习完成')).toBeVisible()
  await expect(page.locator('.final-score')).toHaveCount(0)
})

test('A face alone shows a mirror and permits starting before stepping back', async ({ page }) => {
  await page.setViewportSize({ width: 774, height: 686 })
  let wasmLoads = 0
  page.on('request', (request) => {
    if (request.url().endsWith('.wasm')) wasmLoads++
  })
  await mockCamera(page)
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  const mirror = page.getByLabel('镜像预览')
  await expect(mirror).toBeVisible({ timeout: 5_000 })
  await expect(button(page, '开始跟跳')).toBeEnabled(modelLoad)
  await expect(page.getByText('退后，让肩膀和腰入镜')).toBeVisible()
  await expect(page.getByLabel('举手开场')).toHaveCount(0)
  expect(wasmLoads).toBe(1)
  await expect(mirror).toHaveCSS('transform', 'matrix(-1, 0, 0, 1, 0, 0)')
  expect(await mirror.evaluate((v) => v.clientWidth)).toBeGreaterThan(300)
  const feedback = page.getByRole('status')
  expect(
    await feedback.evaluate((e) => parseFloat(getComputedStyle(e).fontSize)),
  ).toBeGreaterThanOrEqual(26)
  await button(page, '开始跟跳').click()
  await expect(page.getByLabel('领舞')).toBeVisible()
  await expect(page.getByRole('slider')).toHaveCount(0)
  await expect(page.getByRole('group', { name: '练习速度' })).toHaveCount(0)
  await expect(mirror).toHaveCSS('opacity', '1')
  await checkMirrorPosition(page)
  await button(page, '隐藏小窗').click()
  await expect(mirror).toHaveCSS('opacity', '0')
  await expectScore(page)
  await button(page, '暂停').click()
  await button(page, '继续').click()
  await expect(button(page, '显示小窗')).toBeVisible()
  await page.keyboard.press('m')
  await expect(mirror).toHaveCSS('opacity', '1')
  await expect(player(page)).toHaveJSProperty('paused', false)
  for (const [width, height] of [
    [1280, 720],
    [844, 390],
    [390, 844],
    [320, 568],
  ]) {
    await page.setViewportSize({ width, height })
    await checkMirrorPosition(page)
  }
  await page.evaluate(() => {
    document.body.dataset.covered = 'true'
  })
  await expect(page.locator('.breakdown').getByText('未识别')).toHaveCount(5)
  await expect(page.getByText('请站到镜头前，让全身入镜')).toBeVisible()
  await checkMirrorPosition(page)
  await page.evaluate(() => {
    delete document.body.dataset.covered
  })
  await expect(page.locator('.breakdown').getByText('未识别')).toHaveCount(0)
})

test('A setup portrait survives leaving the frame and a zero-score round', async ({ page }) => {
  await page.goto('/cn?song=52')
  await mockCamera(page)
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(page.getByText('退后，让肩膀和腰入镜')).toBeVisible(modelLoad)
  await page.evaluate(() => (document.body.dataset.covered = 'true'))
  await expect(page.getByText('请站到镜头前，让全身入镜')).toBeVisible()
  await button(page, '开始跟跳').click()
  await finishSong(page)
  const results = page.locator('.results')
  await expect(results.locator('.final-score')).toHaveText('0 / 10,000')
  await expect(results.locator('img.portrait')).toBeVisible()
  await expect(results.getByText(/本局未捕捉到动作/)).toBeVisible()
  await expect(results.getByText('10 秒后自动播放下一首')).toBeVisible()
  await expect(results.getByText('Velvet Moon', { exact: true })).toBeVisible()
  await button(page, '暂停连播').click()
  await expect(results.getByText('连播已暂停')).toBeVisible()
  for (const [width, height] of [
    [1280, 720],
    [390, 844],
    [320, 568],
  ]) {
    await page.setViewportSize({ width, height })
    await expect(results.locator('img.portrait')).toBeInViewport({ ratio: 1 })
    await expect(button(page, '恢复连播')).toBeInViewport({ ratio: 1 })
    await expect(button(page, '动作复盘')).toBeInViewport({ ratio: 1 })
  }
  expect(await page.evaluate(() => JSON.stringify(localStorage))).not.toContain('data:image/')
})

test('A failed pose download keeps the mirror live and retry restores recognition', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['camera'])
  const path = '**/vision/pose-full.task'
  await page.route(path, (route) => route.fulfill({ status: 503, body: '' }))
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(page.getByRole('status')).toContainText('动作模型下载失败（HTTP 503）', modelLoad)
  const mirror = page.getByLabel('镜像预览')
  await expect(mirror).toBeVisible()
  const track = await mirror.evaluateHandle(
    (v: HTMLVideoElement) => (v.srcObject as MediaStream).getVideoTracks()[0],
  )
  expect(await track.evaluate((t) => t.readyState)).toBe('live')
  await button(page, '诊断记录').click()
  await expect(page.getByLabel('本机记录')).toHaveValue(/动作模型下载失败（HTTP 503）/)
  await button(page, '关闭记录').click()
  await page.unroute(path)
  await button(page, '重新连接').click()
  await expect(page.getByText('人体已识别')).toBeVisible(modelLoad)
  expect(await track.evaluate((t) => t.readyState)).toBe('ended')
  await button(page, '开始跟跳').click()
  await expectScore(page)
})

test('GPU startup failure releases the worker and keeps the same camera for CPU scoring', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['camera'])
  await page.evaluate(() => {
    const Original = window.Worker
    window.Worker = class extends Original {
      constructor(url: string | URL, options?: WorkerOptions) {
        super(url, options)
        window.Worker = Original
        this.postMessage = (message) => {
          if (!message.gpu) throw new Error('Expected desktop acceleration')
          const video = document.querySelector('video')!
          const stream = video.srcObject as MediaStream
          document.body.dataset.initialTrack = stream.getVideoTracks()[0].id
          this.dispatchEvent(new MessageEvent('message', { data: { error: 'GPU unavailable' } }))
        }
      }
      terminate() {
        super.terminate()
        document.body.dataset.released = 'true'
      }
    }
  })
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(page.getByText('人体已识别')).toBeVisible(modelLoad)
  await expect(page.locator('body')).toHaveAttribute('data-released', 'true')
  const same = await page.locator('video').evaluate((video: HTMLVideoElement) => {
    const track = (video.srcObject as MediaStream).getVideoTracks()[0]
    return track.id === document.body.dataset.initialTrack && track.readyState === 'live'
  })
  expect(same).toBe(true)
  await button(page, '开始跟跳').click()
  await expectScore(page)
})

test('Scoring starts even if face detection cannot load', async ({ page, context }) => {
  await context.grantPermissions(['camera'])
  await page.route('**/vision/face.tflite', (route) => route.abort())
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(page.getByText('人体已识别')).toBeVisible(modelLoad)
  await expect(page.getByText('人脸提示不可用')).toBeVisible()
  await button(page, '开始跟跳').click()
  await expectScore(page)
  await finishSong(page)
  await expect(page.locator('.final-score img.portrait')).toHaveCount(1)
})

test('A real pose and face pass through MediaPipe, then capture stops', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['camera'])
  await page.getByLabel('自动连播').uncheck()
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await startCamera(page)
  const track = await page
    .locator('video')
    .evaluateHandle((v: HTMLVideoElement) => (v.srcObject as MediaStream).getVideoTracks()[0])
  await expectScore(page)
  await finishSong(page)
  await expect(button(page, '再跳一次')).toBeVisible()
  await expect.poll(() => track.evaluate((t) => t.readyState)).toBe('ended')
  await expect(page.locator('.final-score img.portrait')).toHaveCount(1)
  await button(page, '动作复盘').click()
  const review = page.getByRole('dialog', { name: '动作复盘' })
  await review.getByRole('slider').press('Home')
  await expect(review.getByText('你的动作')).toBeVisible()
  await expect(review.locator('canvas')).toHaveCount(2)
  await button(page, '下个易错动作').click()
  await expect(review.getByRole('slider')).not.toHaveValue('1')
  await review.getByRole('slider').press('End')
  await expect(review.locator('.no-pose')).toBeVisible()
  await expect(review.getByText('未识别', { exact: true })).toHaveCount(5)
  await button(page, '关闭复盘').click()
  await button(page, '返回曲库').click()
  await expect(page.getByText(/个人最佳/)).toBeVisible()
  await expect(page.locator('.tile.selected .tile-best')).toBeVisible()
  await page.reload()
  await expect(page.locator('.tile.selected .tile-best')).toBeVisible()
})

test('Switching cameras at setup or pause releases the old lens and keeps the score', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['camera'])
  await mockTwoCameras(page)
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(page.getByText('人体已识别')).toBeVisible(modelLoad)
  await switchCamera(page, 'rear')
  await expect(page.getByLabel('举手开场')).toBeVisible(modelLoad)
  await startCamera(page)
  await expect(page.getByLabel('选择摄像头')).toHaveCount(0)
  await expectScore(page)
  const points = Number(await page.locator('.total').innerText())
  await button(page, '暂停').click()
  const time = await currentTime(page)
  await switchCamera(page, 'front')
  await expect(button(page, '继续')).toBeVisible(modelLoad)
  expect(await currentTime(page)).toBe(time)
  await button(page, '继续').click()
  await expect(page.locator('.self-view')).toBeVisible()
  expect(Number(await page.locator('.total').innerText())).toBeGreaterThanOrEqual(points)
})

test('A blank or frozen setup camera can recover without starting on a stale pose', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['camera'])
  await page.evaluate(() => {
    const play = HTMLVideoElement.prototype.play
    HTMLVideoElement.prototype.play = function () {
      HTMLVideoElement.prototype.play = play
      return new Promise<void>(() => {})
    }
  })
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(page.getByText(/摄像头信号中断/)).toBeVisible()
  await button(page, '重新连接').click()
  await expect(page.getByText('人体已识别')).toBeVisible(modelLoad)
  const video = page.locator('video')
  await video.evaluate((v: HTMLVideoElement) => v.pause())
  await expect(page.getByText(/摄像头信号中断/)).toBeVisible()
  await expect(button(page, '开始跟跳')).toHaveCount(0)
  await expect(page.getByText('人体已识别')).toHaveCount(0)
  await video.evaluate((v: HTMLVideoElement) => v.play())
  await startCamera(page)
  await expectScore(page)
})

test('A stalled stream or unplugged camera preserves the last judged beat', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['camera'])
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await startCamera(page)
  await expectScore(page)
  const video = page.locator('video')
  const score = Number(await page.locator('.total').innerText())
  const progress = await currentTime(page)
  await video.evaluate((v: HTMLVideoElement) => v.pause())
  await expect(page.getByText(/摄像头信号中断/)).toBeVisible()
  await expect(player(page)).toHaveJSProperty('paused', true)
  expect(Math.abs((await currentTime(page)) - progress)).toBeLessThan(0.5)
  await video.evaluate((v: HTMLVideoElement) => v.play())
  await button(page, '继续').click()
  await expect(page.locator('.total')).toBeVisible()
  expect(Number(await page.locator('.total').innerText())).toBeGreaterThanOrEqual(score)
  await video.evaluate((v: HTMLVideoElement) => {
    const track = (v.srcObject as MediaStream).getVideoTracks()[0]
    track.dispatchEvent(new Event('ended'))
  })
  await button(page, '重新连接').click()
  await expect(page.getByText(/已保留.*分/)).toBeVisible()
  await expect(button(page, '继续跟跳')).toBeEnabled(modelLoad)
  await button(page, '继续跟跳').click()
  await expect(page.locator('.self-view')).toBeVisible()
  expect(await currentTime(page)).toBeGreaterThan(progress - 0.5)
  expect(Number(await page.locator('.total').innerText())).toBeGreaterThanOrEqual(score)
})

test('Paired practice uses only the phone camera and keeps the completed score', async ({
  page,
  browser,
}) => {
  test.setTimeout(130_000)
  await page.getByLabel('自动连播').uncheck()
  await button(page, '手机配对').click()
  const qr = page.getByRole('link', { name: '打开手机端' })
  await expect(qr).toHaveAttribute('href', /#phone=[a-f0-9]{32}$/)
  const phone = await browser.newPage({
    viewport: { width: 390, height: 844 },
    isMobile: true,
    hasTouch: true,
    permissions: ['camera'],
  })
  await phone.goto((await qr.getAttribute('href'))!)
  await button(phone, '开启摄像头').click()
  await button(phone, '开始跟跳').click(modelLoad)
  await expectScore(page)
  await finishSong(page)
  await expect(button(phone, '分段练习')).toBeVisible()
  const score = await page.locator('.final-score').innerText()
  const best = await page.evaluate(() => localStorage.getItem('best-1'))
  const camera = phone.locator('video')
  const mirror = page.getByRole('img', { name: '手机镜像预览' })
  const drill = page.getByRole('dialog', { name: '分段练习' })
  await button(phone, '分段练习').click()
  await expect(drill).toBeVisible()
  await expect(drill.getByText(/在手机点/)).toBeVisible()
  await expect(camera).toHaveJSProperty('srcObject', null)
  await button(phone, '单拍评分').click()
  await expect(drill.locator('.drill-rating strong')).toHaveText(/\d+ \/ 100/, modelLoad)
  await expect(page.locator('video')).toHaveJSProperty('srcObject', null)
  await expect(mirror).toHaveCount(0)
  await button(phone, '开启大屏预览').click()
  await expect(mirror).toBeVisible()
  await checkMirrorPosition(page)
  await page.keyboard.press('m')
  await expect(mirror).toHaveCount(0)
  await expect(phone.getByText(/画面传输已暂停/)).toBeVisible()
  await expect(camera).not.toHaveJSProperty('srcObject', null)
  await button(page, '显示小窗').click()
  await expect(mirror).toBeVisible()
  await button(page, '停止评分').click()
  await expect(camera).toHaveJSProperty('srcObject', null)
  await expect(mirror).toHaveCount(0)
  await button(phone, '单拍评分').click()
  await expect(phone.getByText('人体已识别')).toBeVisible(modelLoad)
  await expect(mirror).toHaveCount(0)
  await button(phone, '结束练习').click()
  await expect(drill).toHaveCount(0)
  await expect(camera).toHaveJSProperty('srcObject', null)
  await button(page, '关闭复盘').click()
  await expect(page.locator('.final-score')).toHaveText(score)
  expect(await page.evaluate(() => localStorage.getItem('best-1'))).toBe(best)
  await button(phone, '再跳一次').click()
  await expect(button(phone, '开始跟跳')).toBeVisible(modelLoad)
  await expect(mirror).toHaveCount(0)
  await phone.close()
})

test('Phone sends pose and pause commands to a separate display, then disconnects', async ({
  page,
  browser,
}) => {
  test.setTimeout(170_000)
  await page.evaluate(() => {
    localStorage.setItem('fav-1', '1')
    localStorage.setItem('fav-2', '1')
  })
  await page.reload()
  await button(page, '我的收藏').click()
  await expect(page.locator('.tile')).toHaveCount(2)
  await page.getByLabel('自动连播').uncheck()
  await button(page, '手机配对').click()
  const qr = page.getByRole('link', { name: '打开手机端' })
  await expect(qr.locator('canvas')).toBeVisible()
  await expect(qr).toHaveAttribute('href', /#phone=[a-f0-9]{32}$/)
  const phone = await browser.newPage({
    userAgent:
      'Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 ' +
      '(KHTML, like Gecko) CriOS/143.0.7499.108 Mobile/15E148 Safari/604.1',
    viewport: { width: 390, height: 844 },
    isMobile: true,
    hasTouch: true,
    permissions: ['camera'],
  })
  await phone.goto('/cn')
  await expect(button(phone, '开始跳舞')).toBeVisible()
  await phone.goto((await qr.getAttribute('href'))!)
  await mockTwoCameras(phone)
  await expect(page.getByText('请在手机上开启摄像头')).toBeVisible()
  await expect(button(page, '开始跟跳')).toBeDisabled()
  let loadPose!: () => void
  const waitForPreview = new Promise<void>((resolve) => {
    loadPose = resolve
  })
  await phone.route('**/vision/pose-full.task', async (route) => {
    await waitForPreview
    await route.continue()
  })
  await button(phone, '开启摄像头').click()
  await expect(phone.getByLabel('镜像预览')).toBeVisible({ timeout: 5_000 })
  await expect(page.getByText('手机正在启动动作识别…')).toBeVisible()
  const mirror = page.getByRole('img', { name: '手机镜像预览' })
  await expect(button(phone, '开启大屏预览')).toBeVisible()
  await button(phone, '退出配对').click({ trial: true })
  await phone.setViewportSize({ width: 844, height: 390 })
  await expect(phone.getByRole('status')).toBeInViewport({ ratio: 1 })
  await expect(button(phone, '开启大屏预览')).toBeInViewport({ ratio: 1 })
  await expect(mirror).toHaveCount(0)
  await button(phone, '开启大屏预览').click()
  await expect(mirror).toBeVisible({ timeout: 5_000 })
  await expect(mirror).toHaveJSProperty('naturalWidth', 480)
  await expect(button(page, '开始跟跳')).toBeDisabled()
  await expect(button(phone, '开始跟跳')).toHaveCount(0)
  loadPose()
  await phone.setViewportSize({ width: 390, height: 844 })
  await expect(phone.getByText(/已检测到人脸|正面入镜/)).toBeVisible(modelLoad)
  await button(phone, '关闭大屏预览').click()
  await expect(mirror).toHaveCount(0)
  await button(phone, '开启大屏预览').click()
  await expect(mirror).toBeVisible()
  await expect(page.getByText('人体已识别')).toBeVisible(modelLoad)
  await phone.locator('video').evaluate((v: HTMLVideoElement) => v.pause())
  await expect(page.getByText('请在手机上检查摄像头或重试')).toBeVisible()
  await expect(button(page, '开始跟跳')).toBeDisabled()
  await expect(button(phone, '重试')).toBeVisible()
  await phone.locator('video').evaluate((v: HTMLVideoElement) => v.play())
  await expect(page.getByText('人体已识别')).toBeVisible()
  await switchCamera(phone, 'rear')
  await expect(button(phone, '开启大屏预览')).toBeVisible()
  await expect(mirror).toHaveCount(0)
  await expect(page.getByText('人体已识别')).toBeVisible(modelLoad)
  await button(phone, '开启大屏预览').click()
  await expect(mirror).toBeVisible()
  await button(phone, '开始跟跳').click()
  await expect(page.locator('video')).toHaveJSProperty('srcObject', null)
  await expect(mirror).toHaveJSProperty('naturalWidth', 320)
  await checkMirrorPosition(page)
  await button(page, '隐藏小窗').click()
  await expect(mirror).toHaveCount(0)
  await expect(phone.getByText(/画面传输已暂停/)).toBeVisible()
  await expectScore(page)
  await button(page, '显示小窗').click()
  await expect(mirror).toBeVisible()
  await button(phone, '关闭大屏预览').click()
  await expect(mirror).toHaveCount(0)
  await expect(button(page, '显示小窗')).toHaveCount(0)
  await button(phone, '开启大屏预览').click()
  await expect(mirror).toBeVisible()
  await button(phone, '暂停').click()
  await expect(player(page)).toHaveJSProperty('paused', true)
  await expect(mirror).toBeVisible()
  await page.getByText('投屏延迟补偿 · 0 ms').click()
  const correction = page.getByRole('slider', { name: '投屏延迟补偿' })
  await correction.fill('250')
  await expect(page.getByText('投屏延迟补偿 · 250 ms')).toBeVisible()
  await button(phone, '继续').click()
  await expect(player(page)).toHaveJSProperty('paused', false)
  await expect(mirror).toHaveJSProperty('naturalWidth', 320)
  await finishSong(page)
  await expect(mirror).toHaveCount(0)
  await expect(phone.getByText(/摄像头已关闭/)).toBeVisible()
  await expect(phone.locator('video')).toHaveJSProperty('srcObject', null)
  const points = parseInt(await page.locator('.final-score').innerText())
  await expect(phone.getByRole('heading')).toHaveText(points + ' 分')
  await button(phone, '再跳一次').click()
  await expect(page.getByRole('heading', { name: 'Sunset Rush' })).toBeVisible()
  await button(phone, '开始跟跳').click()
  await expect(mirror).toHaveCount(0)
  await expect(page.locator('.total')).toHaveText('00000')
  await button(phone, '暂停').click()
  await expect(page.getByText('投屏延迟补偿 · 250 ms')).toBeVisible()
  await button(phone, '继续').click()
  await finishSong(page)
  await button(phone, '下一首').click()
  await expect(page.getByRole('heading', { name: 'Laser Loop' })).toBeVisible()
  await expect(button(phone, '开启大屏预览')).toBeVisible()
  await expect(mirror).toHaveCount(0)
  await startCamera(page)
  await expectScore(page)
  const prior = await currentTime(page)
  const score = Number(await page.locator('.total').innerText())
  const previousLink = phone.url()
  await button(phone, '结束连接').click()
  await expect(button(phone, '开始跳舞')).toBeVisible()
  await expect(button(page, '重新连接')).toBeVisible()
  await expect(player(page)).toHaveJSProperty('paused', true)
  await button(page, '重新连接').click()
  await expect(qr).toHaveAttribute('href', /#phone=[a-f0-9]{32}$/)
  const nextLink = (await qr.getAttribute('href'))!
  expect(nextLink).not.toBe(previousLink)
  await phone.goto(nextLink)
  await button(phone, '开启摄像头').click()
  await expect(button(page, '继续跟跳')).toBeEnabled(modelLoad)
  await button(phone, '继续跟跳').click()
  await expect(page.locator('.total')).toBeVisible()
  expect(Number(await page.locator('.total').innerText())).toBeGreaterThanOrEqual(score)
  expect(await currentTime(page)).toBeGreaterThan(prior - 0.5)
  await expect(mirror).toHaveCount(0)
  await finishSong(page)
  await phone.getByLabel('手机选歌').selectOption('60')
  await expect(page).toHaveURL(/\?song=60$/)
  await expect(page.getByRole('heading', { name: 'Supercharged' })).toBeVisible()
  await expect(button(phone, '开始跟跳')).toBeVisible(modelLoad)
  await expect(mirror).toHaveCount(0)
  expect(phone.url()).toBe(nextLink)
  await phone.close()
})

if (process.env.E2E_MOTION === '1' && !process.env.E2E_URL) {
  test('The animated camera stream triggers hands-free play and scores the full song', async ({
    page,
  }) => {
    test.setTimeout(150_000)
    await page.evaluate(async (track) => {
      const source = '/tests/performer.ts'
      const { performer } = await import(source)
      const { canvas, draw } = performer(track)
      navigator.mediaDevices.getUserMedia = async () => {
        const stream = canvas.captureStream(25)
        const start = performance.now()
        function update() {
          if (!stream.active) return
          const t = document.querySelector('audio')!.currentTime
          const intro = performance.now() - start > 3500 ? 'raise' : 'open'
          draw(t, t > 0 ? undefined : intro)
          window.setTimeout(update, 40)
        }
        update()
        return stream
      }
    }, songs[0])
    await button(page, '开始跳舞').click()
    await button(page, /本机摄像头/).click()
    await expect(page.getByLabel('领舞')).toBeVisible(modelLoad)
    await expect(page.locator('.song-title')).toContainText(songs[0].title)
    await expect(page.locator('.final-score')).toBeVisible({ timeout: 110_000 })
    const score = await page.locator('.final-score').innerText()
    console.log('Synthetic camera', score)
    expect(parseInt(score, 10)).toBeGreaterThan(7000)
  })
}

const scanDuo = process.env.E2E_MOTION === 'duo'
if ((process.env.E2E_MOTION === 'all' || scanDuo) && !process.env.E2E_URL) {
  for (const song of songs) {
    test('Vision scan ' + song.id + ' ' + song.title, async ({ page }) => {
      test.setTimeout(240_000)
      const results = await page.evaluate(
        async ({ track, duo }) => {
          const source = '/tests/performer.ts'
          const { scan } = await import(source)
          return scan(track, duo)
        },
        { track: song, duo: scanDuo },
      )
      console.log(song.title, JSON.stringify(results))
      expect(results).toHaveLength(scanDuo ? 2 : 1)
      for (const result of results) expect(result.score).toBeGreaterThan(scanDuo ? 8500 : 7000)
      if (scanDuo) expect(Math.abs(results[1].score - results[0].score)).toBeLessThan(500)
    })
  }
}
