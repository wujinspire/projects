import { readFileSync } from 'node:fs'

import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'

import songs from '../src/tracks.json' with { type: 'json' }

const button = (page: Page, name: string | RegExp) =>
  page.getByRole('button', { name, exact: true })
const scores = (page: Page) => page.locator('.pair-board .total')
const ready = { timeout: 45_000 }

async function pairCamera(page: Page, portrait = false) {
  const photo = readFileSync('.studio/pose.jpg').toString('base64')
  await page.evaluate(
    async ({ src, portrait }) => {
      const image = new Image()
      image.src = src
      await image.decode()
      navigator.mediaDevices.getUserMedia = async () => {
        const canvas = document.createElement('canvas')
        canvas.width = portrait ? 720 : 1240
        canvas.height = portrait ? 1280 : 680
        const c = canvas.getContext('2d')!
        const stream = canvas.captureStream(20)
        function draw() {
          if (stream.getVideoTracks()[0].readyState === 'ended') return
          c.fillStyle = '#445564'
          c.fillRect(0, 0, canvas.width, canvas.height)
          c.save()
          const scale = canvas.width / 1240
          c.translate(0, (canvas.height - 680 * scale) / 2)
          c.scale(scale, scale)
          for (const i of [1, 2]) {
            if (document.body.dataset.missing === String(i)) continue
            c.save()
            c.translate(i === 1 ? 930 : 310, 340)
            c.rotate((i === 1 ? 0.05 : -0.09) * (portrait ? 3 : 1))
            if (i === 2) c.scale(-0.86, 0.86)
            if (document.body.dataset.faces)
              c.drawImage(image, 380, 180, 240, 160, -310, -206, 620, 413)
            else c.drawImage(image, 190, 0, 620, 667, -310, -333, 620, 667)
            c.restore()
          }
          c.restore()
          requestAnimationFrame(draw)
        }
        draw()
        return stream
      }
    },
    { src: 'data:image/jpeg;base64,' + photo, portrait },
  )
}

async function finish(page: Page) {
  await page.locator('audio').evaluate((a: HTMLAudioElement) => {
    a.currentTime = a.duration - 0.6
  })
  await expect(page.locator('.pair-results .final-score')).toHaveCount(2)
}

test('Two-player demo previews uneven timing, separate scores and reviews without camera access', async ({
  page,
}) => {
  await page.goto('/')
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      document.body.dataset.requested = 'yes'
      throw new Error('Demo should not use the camera')
    }
  })
  await button(page, '开始跳舞').click()
  await button(page, '双人').click()
  await button(page, '双人模拟').click()
  const preview = page.getByLabel('双人模拟动作')
  await expect(preview).toBeVisible()
  await page.keyboard.press('m')
  await expect(preview).toBeHidden()
  await button(page, '显示小窗').click()
  await expect(preview).toBeVisible()
  await page.waitForFunction(() => document.querySelector('audio')!.currentTime > 6)
  await expect(page.getByText('未入镜')).toHaveCount(0)
  await finish(page)
  const [p1, p2] = (await page.locator('.final-score').allTextContents()).map(Number)
  expect(p1).toBeGreaterThan(p2)
  expect(p2).toBeGreaterThan(0)
  await button(page, '查看 P2 成绩').click()
  await button(page, '动作复盘').click()
  await expect(page.getByText('P2 的动作')).toBeVisible()
  await button(page, '关闭复盘').click()
  await button(page, '再跳一次').click()
  await expect(scores(page)).toHaveText(['00000', '00000'])
  await expect(page.locator('body')).not.toHaveAttribute('data-requested')
})

test('Portrait camera recognizes tilted dancers and respects a manual player choice', async ({
  page,
}) => {
  await page.goto('/')
  await pairCamera(page, true)
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(button(page, '双人')).toHaveAttribute('aria-pressed', 'true', ready)
  await expect(page.getByText('已入镜', { exact: true })).toHaveCount(2)
  await expect(page.getByText(/已检测到人脸|人脸正面入镜/)).toHaveCount(2)
  await button(page, '单人').click()
  await expect(page.locator('.player-signals')).toHaveCount(0)
  await expect(page.getByText('人体已识别')).toBeVisible()
  await button(page, '双人').click()
  await expect(page.getByText('已入镜', { exact: true })).toHaveCount(2)
  await button(page, '开始跟跳').click()
  await expect(scores(page).first()).not.toHaveText('00000')
  await expect(scores(page).last()).not.toHaveText('00000')
})

test('Two faces alone give specific setup help and no dance points', async ({ page }) => {
  await page.goto('/')
  await pairCamera(page)
  await page.evaluate(() => (document.body.dataset.faces = 'yes'))
  await button(page, '开始跳舞').click()
  await button(page, '双人').click()
  await button(page, /本机摄像头/).click()
  await expect(page.getByText(/已检测到人脸|人脸正面入镜/)).toHaveCount(2, ready)
  await expect(page.getByText('退后，让两人全身入镜')).toBeVisible()
  await button(page, '开始跟跳').click()
  await expect(page.locator('.pair-board')).toBeVisible()
  await page.waitForFunction(() => document.querySelector('audio')!.currentTime > 6)
  await finish(page)
  await expect(page.locator('.pair-results .final-score')).toHaveText(['0', '0'])
})

test('Duo auto-detects two faces and keeps points, misses and reviews separate', async ({
  page,
}) => {
  test.setTimeout(90_000)
  await page.goto('/')
  await pairCamera(page)
  await button(page, '开始跳舞').click()
  await expect(button(page, '自动')).toHaveAttribute('aria-pressed', 'true')
  await expect(button(page, '宽松')).toHaveAttribute('aria-pressed', 'true')
  await button(page, /本机摄像头/).click()
  await expect(button(page, '双人')).toHaveAttribute('aria-pressed', 'true', ready)
  await expect(page.getByText('已入镜', { exact: true })).toHaveCount(2)
  await expect(page.getByText(/已检测到人脸|人脸正面入镜/)).toHaveCount(2)
  await page.evaluate(() => (document.body.dataset.missing = '2'))
  await expect(page.getByText(/P2 请站到画面右侧/)).toBeVisible()
  await button(page, '开始跟跳').click()
  await expect(scores(page)).toHaveCount(2)
  await expect(page.locator('.self-view')).toBeVisible()
  await button(page, '隐藏小窗').click()
  await expect(scores(page).first()).not.toHaveText('00000')
  await expect(scores(page).last()).toHaveText('00000')
  const left = await scores(page).first().innerText()
  await button(page, '暂停').click()
  await page.evaluate(() => (document.body.dataset.missing = '1'))
  await button(page, '继续').click()
  await page.keyboard.press('m')
  await expect(page.locator('.self-view')).toBeVisible()
  await expect(scores(page).last()).not.toHaveText('00000')
  await expect(scores(page).first()).toHaveText(left)
  await finish(page)
  await expect(page.locator('video')).toHaveJSProperty('srcObject', null)
  for (const i of [1, 2]) {
    await button(page, '查看 P' + i + ' 成绩').click()
    await button(page, '动作复盘').click()
    const dialog = page.getByRole('dialog', { name: '动作复盘' })
    await dialog.getByRole('slider').press('Home')
    await expect(dialog.locator('.timeline i')).toHaveCount(78)
    await expect(dialog.getByText('P' + i + ' 的动作')).toBeVisible()
    await expect(dialog.locator('.no-pose')).toHaveCount(i === 1 ? 0 : 1)
    await button(page, '关闭复盘').click()
  }
  await button(page, '再跳一次').click()
  await expect(button(page, '双人')).toHaveAttribute('aria-pressed', 'true')
  await button(page, '开始跟跳').click()
  await expect(scores(page)).toHaveText(['00000', '00000'])
  await button(page, '暂停').click()
  await button(page, '返回曲库').click()
  await expect(page.getByText(/个人最佳/)).toHaveCount(0)
  expect(
    await page.evaluate(() => Object.keys(localStorage).filter((k) => k.startsWith('best-'))),
  ).toEqual([])
})

test('Paired phone selects duo and strict scoring, then receives both scores', async ({
  page,
  browser,
}) => {
  test.setTimeout(120_000)
  await page.goto('/')
  await button(page, '手机配对').click()
  const qr = page.getByRole('link', { name: '打开手机端' })
  await expect(qr).toHaveAttribute('href', /#phone=[a-f0-9]{32}$/)
  const phone = await browser.newPage({
    viewport: { width: 390, height: 844 },
    isMobile: true,
    hasTouch: true,
  })
  await phone.goto((await qr.getAttribute('href'))!)
  await pairCamera(phone)
  await button(phone, '开启摄像头').click()
  await expect(button(phone, '双人')).toHaveAttribute('aria-pressed', 'true', ready)
  await button(phone, '严格').click()
  await expect(button(page, '严格')).toHaveAttribute('aria-pressed', 'true')
  await button(phone, '开启大屏预览').click()
  await expect(page.getByRole('img', { name: '手机镜像预览' })).toBeVisible()
  await button(phone, '开始跟跳').click()
  await expect(page.getByText('双人 · 严格')).toBeVisible()
  await expect(page.locator('video')).toHaveJSProperty('srcObject', null)
  await expect(scores(page).first()).not.toHaveText('00000')
  await expect(scores(page).last()).not.toHaveText('00000')
  await button(phone, '暂停').click()
  await expect(page.getByText('已暂停')).toBeVisible()
  const values = await scoresOnPhone(phone)
  expect(values.every((n) => n > 0)).toBeTruthy()
  await button(phone, '继续').click()
  await expect(scores(page)).toHaveText(values.map((n) => String(n).padStart(5, '0')))
  await finish(page)
  const results = await page.locator('.pair-results .final-score').allTextContents()
  await expect(button(phone, '再跳一次')).toBeVisible()
  expect(await scoresOnPhone(phone)).toEqual(results.map(Number))
  await expect(phone.locator('video')).toHaveJSProperty('srcObject', null)
  await button(phone, '下一首').click()
  await expect(page.getByRole('heading', { name: songs[1].title })).toBeVisible()
  await expect(button(phone, '开始跟跳')).toBeEnabled(ready)
  await expect(button(phone, '双人')).toHaveAttribute('aria-pressed', 'true')
  await phone.close()
})

async function scoresOnPhone(page: Page) {
  const totals = await page.locator('.pair-totals span').allTextContents()
  expect(totals).toHaveLength(2)
  return totals.map((t) => Number(t.split(' ')[1]))
}

if (process.env.E2E_MOTION === '1' && !process.env.E2E_URL) {
  test('Two animated dancers at different distances start hands-free and score the full song', async ({
    page,
  }) => {
    test.setTimeout(150_000)
    await page.goto('/')
    await page.evaluate(async (track) => {
      const path = '/tests/performer.ts'
      const { duet } = await import(path)
      const { canvas, draw } = duet(track)
      navigator.mediaDevices.getUserMedia = async () => {
        const stream = canvas.captureStream(25)
        function update() {
          if (stream.getVideoTracks()[0].readyState === 'ended') return
          const t = document.querySelector('audio')!.currentTime
          const ready = document.body.dataset.bothReady ? 'raise' : 'p1'
          const intro = document.querySelector('.player-signals') ? ready : 'open'
          draw(t, t > 0 ? undefined : intro)
          requestAnimationFrame(update)
        }
        update()
        return stream
      }
    }, songs[0])
    await button(page, '开始跳舞').click()
    await button(page, /本机摄像头/).click()
    await expect(page.getByText('P2 也请举高双手')).toBeVisible(ready)
    await page.waitForTimeout(1250)
    await expect(page.locator('.pair-board')).toHaveCount(0)
    await page.evaluate(() => (document.body.dataset.bothReady = 'yes'))
    await expect(page.locator('.pair-board')).toBeVisible(ready)
    await expect(page.locator('.pair-results')).toBeVisible({ timeout: 110_000 })
    const totals = (await page.locator('.pair-results .final-score').allTextContents()).map(Number)
    console.log('Synchronized dancers', totals)
    expect(totals).toHaveLength(2)
    expect(Math.min(...totals)).toBeGreaterThan(8500)
    expect(Math.abs(totals[1] - totals[0])).toBeLessThan(500)
    await expect(page.locator('video')).toHaveJSProperty('srcObject', null)
  })
}
