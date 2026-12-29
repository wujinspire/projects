import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'

import { target } from '../src/dance'

const button = (page: Page, name: string | RegExp) =>
  page.getByRole('button', { name, exact: true })

async function finish(page: Page) {
  const audio = page.locator('audio')
  await expect
    .poll(() =>
      audio.evaluate((a: HTMLAudioElement) => Number.isFinite(a.duration) && a.currentTime > 0),
    )
    .toBe(true)
  await audio.evaluate((a: HTMLAudioElement) => {
    a.currentTime = a.duration - 0.55
  })
  await expect(page.locator('.game.result')).toBeVisible()
}

async function watchTransition(page: Page) {
  await page.evaluate(() => {
    function check() {
      if (document.querySelector('.game.setup .setup-panel'))
        document.body.dataset.setupFlash = 'yes'
      if (!document.querySelector('.game.playing')) requestAnimationFrame(check)
    }
    requestAnimationFrame(check)
  })
}

test('Regular and K-pop shelves hide archived links and preserve the active playlist', async ({
  page,
}) => {
  await page.goto('/cn?song=11')
  await expect(page.locator('h1')).toHaveText('Sunset Rush')
  await expect(page.getByLabel('自动连播')).toBeChecked()
  await button(page, '常规').click()
  await expect(page.locator('.tile')).toHaveCount(10)
  await expect(button(page, '下一页')).toHaveCount(0)
  await button(page, 'K-pop').click()
  await expect(page.locator('h1')).toHaveText('Cherry Circuit')
  await expect(page.locator('.tile')).toHaveCount(10)
  await page.locator('.tile').last().click()
  await button(page, '开始跳舞').click()
  await expect(page.getByRole('link', { name: '打开手机端' })).toHaveAttribute(
    'href',
    /#phone=[a-f0-9]{32}$/,
  )
  await button(page, '自由练习').click()
  await finish(page)
  await button(page, /下一首 · Cherry Circuit/).click()
  await expect(page).toHaveURL(/song=51$/)
})

test('Phone starts and chains hands-free, with the private portrait kept on that phone', async ({
  page,
  browser,
}) => {
  test.setTimeout(120000)
  await page.goto('/cn')
  await button(page, '开始跳舞').click()
  const qr = page.getByRole('link', { name: '打开手机端' })
  await expect(qr).toHaveAttribute('href', /#phone=[a-f0-9]{32}$/)
  const phone = await browser.newPage({
    viewport: { width: 390, height: 844 },
    isMobile: true,
    hasTouch: true,
    permissions: ['camera'],
  })
  let photoUpload = false
  for (const tab of [page, phone])
    tab.on('request', (req) => {
      if (req.postData()?.includes('data:image/')) photoUpload = true
    })
  await phone.goto((await qr.getAttribute('href'))!)
  await phone.getByLabel(/结算时把本局头像/).uncheck()
  await button(phone, '开启摄像头').click()
  await expect(page.locator('.game.playing')).toBeVisible({ timeout: 45000 })
  await expect(page.locator('.total')).not.toHaveText('00000')
  await finish(page)
  await expect(phone.locator('img.portrait')).toHaveCount(1)
  await expect(page.locator('.portrait.fallback')).toHaveCount(1)
  await expect(page.getByText(/头像仅在手机显示/)).toBeVisible()
  await expect(phone.getByText('头像仅在手机显示')).toBeVisible()
  await expect(page.getByText(/秒后自动播放下一首/)).toBeVisible()
  await expect(phone.getByText(/秒后自动播放下一首/)).toBeVisible()
  await expect(button(phone, '暂停连播')).toBeVisible()
  await button(phone, '暂停连播').click()
  await expect(page.getByText(/连播已暂停/)).toBeVisible()
  await phone.setViewportSize({ width: 667, height: 375 })
  await expect(phone.locator('img.portrait')).toBeInViewport({ ratio: 1 })
  await expect(button(phone, '恢复连播')).toBeInViewport({ ratio: 1 })
  await expect(button(phone, '结束连接')).toBeInViewport({ ratio: 1 })
  await phone.setViewportSize({ width: 390, height: 844 })
  await watchTransition(page)
  await button(phone, '恢复连播').click()
  await expect(page).toHaveURL(/song=2$/, { timeout: 25000 })
  await expect(page.locator('.game.playing')).toBeVisible()
  expect(await page.locator('body').getAttribute('data-setup-flash')).toBeNull()
  await expect(phone.locator('img.portrait')).toHaveCount(0)
  await expect(page.locator('.total')).toHaveCount(1)
  await expect(page.locator('.total')).not.toHaveText('00000')
  expect(photoUpload).toBe(false)
  for (const tab of [phone, page]) {
    expect(await tab.evaluate(() => JSON.stringify(localStorage))).not.toContain('data:image/')
  }
  await finish(page)
  await phone.locator('video').evaluate((video: HTMLVideoElement) => {
    const stream = video.srcObject as MediaStream
    stream.getVideoTracks()[0].dispatchEvent(new Event('ended'))
  })
  await expect(page).toHaveURL(/song=3$/, { timeout: 20000 })
  await expect(page.getByText('请在手机上检查摄像头或重试')).toBeVisible()
  await expect(page.locator('audio')).toHaveJSProperty('paused', true)
  await button(phone, '重试').click()
  await expect(page.locator('.game.playing')).toBeVisible()
  await expect(page.locator('.total')).not.toHaveText('00000')
  await finish(page)
  await button(phone, '关闭镜头').click()
  await expect(phone.locator('video')).toHaveJSProperty('srcObject', null)
  await expect(page.locator('.intermission')).toHaveCount(0)
  await phone.close()
})

test('Gestures cannot interrupt a song, held final pose cannot restart, X then wave skips', async ({
  page,
  context,
}) => {
  test.setTimeout(90_000)
  await context.grantPermissions(['camera'])
  await page.goto('/cn')
  await page.evaluate(
    (poses) => {
      const canvas = document.createElement('canvas')
      canvas.width = 320
      canvas.height = 240
      const c = canvas.getContext('2d')!
      navigator.mediaDevices.getUserMedia = async () => {
        const stream = canvas.captureStream(22)
        function draw() {
          if (!stream.active) return
          c.fillRect(0, 0, 320, 240)
          requestAnimationFrame(draw)
        }
        draw()
        return stream
      }
      const empty = { body: null, face: false, facing: false }
      class PoseStream {
        onmessage!: (event: { data: unknown }) => void
        postMessage(data: { gpu: boolean } | { image: ImageBitmap; time: number }) {
          if ('gpu' in data) {
            setTimeout(() => this.onmessage({ data: 'ready' }), 50)
            return
          }
          const { image, time } = data
          image.close()
          const action = document.body.dataset.gesture as keyof typeof poses
          const body = structuredClone(poses[action] ?? poses.open)
          if (action === 'wave') body.rightArm[2].x += 110 * Math.sin(time / 170)
          const frame = action === 'absent' ? empty : { body, face: true, facing: true, x: 0.45 }
          const delay = document.querySelector('.playing') || document.body.dataset.late ? 650 : 0
          const send = () => this.onmessage({ data: { time: time - delay, frame, partner: empty } })
          if (action === 'absent' && document.querySelector('.game.setup')) setTimeout(send, 180)
          else send()
        }
        terminate() {}
      }
      window.Worker = PoseStream as unknown as typeof Worker
    },
    {
      open: target('open'),
      cross: target('cross'),
      wave: target('Rwave'),
      raise: target('raise'),
      absent: target('rest'),
    },
  )
  const gesture = (name: string) =>
    page.evaluate((name) => {
      document.body.dataset.gesture = name
    }, name)
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(page.getByText('人体已识别')).toBeVisible()
  await gesture('raise')
  await expect(page.locator('.game.playing')).toBeVisible()
  await gesture('cross')
  await page.waitForTimeout(1150)
  await gesture('wave')
  await page.waitForTimeout(1450)
  await expect(page.locator('.game.playing')).toBeVisible()
  await gesture('open')
  await expect(page.locator('.total')).not.toHaveText('00000')
  await expect(page).not.toHaveURL(/song=/)
  await gesture('raise')
  await finish(page)
  await page.waitForTimeout(3500)
  await expect(page.locator('.game.result')).toBeVisible()
  await gesture('absent')
  await expect(page.getByText(/秒后自动播放下一首/)).toBeVisible()
  await gesture('cross')
  await expect(page.getByText(/连播已暂停/)).toBeVisible()
  await gesture('wave')
  await expect(page).toHaveURL(/song=2$/)
  await gesture('open')
  await expect(page.locator('.game.playing')).toBeVisible()
  await finish(page)
  await gesture('open')
  await expect(page.getByText(/秒后自动播放下一首/)).toBeVisible()
  await gesture('cross')
  await expect(page.getByText(/连播已暂停/)).toBeVisible()
  await gesture('raise')
  await expect(page).toHaveURL(/song=3$/)
  await expect(page.locator('.game.playing')).toBeVisible()
  await gesture('absent')
  await finish(page)
  const finished = Date.now()
  await expect(page.getByText('10 秒后自动播放下一首')).toBeVisible()
  await expect(page.getByText(/未拍到清晰头像/)).toBeVisible()
  await expect(page.getByText('5 秒后自动播放下一首')).toBeVisible()
  await watchTransition(page)
  await expect(page).toHaveURL(/song=4$/)
  await expect(page.locator('.game.playing')).toBeVisible()
  expect(await page.locator('body').getAttribute('data-setup-flash')).toBeNull()
  expect(Date.now() - finished).toBeGreaterThan(8900)
  expect(Date.now() - finished).toBeLessThan(12500)

  await finish(page)
  await expect(page.getByText('5 秒后自动播放下一首')).toBeVisible()
  await page.evaluate(() => (document.body.dataset.late = '1'))
  await expect(page).toHaveURL(/song=5$/)
  await expect(page.getByText('镜头延迟较高，恢复后自动播放。')).toBeVisible()
  await expect(page.locator('.setup-panel')).toHaveCount(0)
  await expect(page.locator('audio')).toHaveJSProperty('paused', true)
  await page.evaluate(() => delete document.body.dataset.late)
  await expect(page.locator('.game.playing')).toBeVisible()
})
