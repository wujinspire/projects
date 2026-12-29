import { readFileSync } from 'node:fs'

import { expect, test } from '@playwright/test'
import type { Browser, Page } from '@playwright/test'

import { chart } from '../src/dance'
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
          const missing = document.body.dataset.missing
          for (const i of [1, 2]) {
            if (missing === 'both' || missing === String(i)) continue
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
          window.setTimeout(draw, 50)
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

async function expectPairPortraits(page: Page) {
  const images = page.locator('.pair-results img.portrait')
  await expect(images).toHaveCount(2)
  const sources = await images.evaluateAll((list: HTMLImageElement[]) =>
    Promise.all(
      list.map(async (img) => {
        await img.decode()
        return img.src
      }),
    ),
  )
  expect(new Set(sources).size).toBe(2)
}

test('Two-player demo previews uneven timing, separate scores and reviews without camera access', async ({
  page,
}) => {
  await page.goto('/cn')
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
  await page.goto('/cn')
  await pairCamera(page, true)
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(button(page, '自动')).toHaveText('自动 · 2人', ready)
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
  await finish(page)
  await expectPairPortraits(page)
  expect(await page.evaluate(() => JSON.stringify(localStorage).includes('image/jpeg'))).toBe(false)
})

test('Two faces alone give two portraits and no dance points in explicit duo mode', async ({
  page,
}) => {
  await page.goto('/cn')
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
  await expectPairPortraits(page)
  await button(page, '暂停连播').click()
  for (const [width, height] of [
    [1280, 720],
    [844, 390],
    [375, 667],
  ]) {
    await page.setViewportSize({ width, height })
    await expect(button(page, '查看 P1 成绩')).toBeInViewport({ ratio: 1 })
    await expect(button(page, '查看 P2 成绩')).toBeInViewport({ ratio: 1 })
    await expect(button(page, '返回曲库')).toBeInViewport({ ratio: 1 })
    await expect(button(page, '动作复盘')).toBeInViewport({ ratio: 1 })
  }
})

test('Both opening portraits survive leaving immediately after automatic duo confirmation', async ({
  page,
}) => {
  await page.goto('/cn?song=52')
  await pairCamera(page)
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(button(page, '自动')).toHaveText('自动 · 2人', ready)
  await button(page, '开始跟跳').click()
  await expect(scores(page)).toHaveCount(2)
  await page.evaluate(() => (document.body.dataset.missing = 'both'))
  await expect(page.locator('.player-score .out-of-frame')).toHaveCount(2)
  await finish(page)
  await expect(page.locator('.pair-results .final-score')).toHaveText(['0', '0'])
  await expectPairPortraits(page)
  await expect(page.getByText(/秒后自动播放下一首/)).toBeVisible()
})

test('Automatic mode drops a departed second player and records only one score', async ({
  page,
}) => {
  await page.goto('/cn')
  await pairCamera(page)
  await button(page, '开始跳舞').click()
  await button(page, /本机摄像头/).click()
  await expect(button(page, '自动')).toHaveText('自动 · 2人', ready)
  await expect(button(page, '双人')).toHaveAttribute('aria-pressed', 'false')
  await page.evaluate(() => (document.body.dataset.missing = '2'))
  await expect(button(page, '自动')).toHaveText('自动 · 1人')
  await button(page, '开始跟跳').click()
  await expect(page.locator('.total')).toHaveCount(1)
  await expect(page.locator('.total')).not.toHaveText('00000')
  await page.locator('audio').evaluate((a: HTMLAudioElement) => {
    a.currentTime = a.duration - 0.6
  })
  await expect(page.locator('.final-score')).toHaveCount(1)
  await button(page, '诊断记录').click()
  const log = page.getByLabel('本机记录')
  await expect(log).toHaveValue(/确认双人/)
  await expect(log).toHaveValue(/回到单人/)
  await expect(log).toHaveValue(/Sunset Rush 开场 · 自动 → 单人 · 检出 1 人 · 宽松/)
  await expect(log).toHaveValue(/Sunset Rush 结算 · [1-9]\d* 分/)
  await expect(log).toHaveValue(/捕捉到动作 P1 [1-9]\d*\/51 拍/)
  const latest = await log.inputValue()
  await page.reload()
  await button(page, '玩法说明').click()
  await button(page, '诊断记录').click()
  await expect(log).toHaveValue(latest)
  await page.evaluate(() => {
    navigator.clipboard.writeText = async (value) => {
      document.body.dataset.copied = value
    }
  })
  await button(page, '复制记录').click()
  await expect(page.getByText('已复制')).toBeVisible()
  await expect(page.locator('body')).toHaveAttribute('data-copied', latest.replaceAll('\n\n', '\n'))
  await button(page, '清空记录').click()
  await expect(log).toHaveValue('')
  await button(page, '关闭记录').click()
  await expect(button(page, '去选歌')).toBeVisible()
  expect(await page.evaluate(() => localStorage.getItem('dance-diagnostics'))).toBeNull()
  expect(await page.evaluate(() => localStorage.getItem('best-relaxed-1'))).toBeTruthy()
})

test('Manual duo keeps points, misses and reviews separate even after one dancer leaves', async ({
  page,
}) => {
  test.setTimeout(90_000)
  await page.goto('/cn')
  await pairCamera(page)
  await button(page, '开始跳舞').click()
  await expect(button(page, '自动')).toHaveAttribute('aria-pressed', 'true')
  await expect(button(page, '宽松')).toHaveAttribute('aria-pressed', 'true')
  await button(page, /本机摄像头/).click()
  await expect(button(page, '自动')).toHaveText('自动 · 2人', ready)
  await button(page, '双人').click()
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
  await button(page, '结束连播并关闭镜头').click()
  await expect(page.locator('video')).toHaveJSProperty('srcObject', null)
  await button(page, '诊断记录').click()
  await expect(page.getByLabel('本机记录')).toHaveValue(/手选双人 → 双人 · 检出 1 人/)
  await expect(page.getByLabel('本机记录')).toHaveValue(
    /捕捉到动作 P1 [1-9]\d*\/51 拍 · P2 [1-9]\d*\/51 拍/,
  )
  await button(page, '关闭记录').click()
  for (const i of [1, 2]) {
    await button(page, '查看 P' + i + ' 成绩').click()
    await button(page, '动作复盘').click()
    const dialog = page.getByRole('dialog', { name: '动作复盘' })
    await dialog.getByRole('slider').press('Home')
    await expect(dialog.locator('.timeline i')).toHaveCount(chart(songs[0]).length)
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

async function pairPhone(page: Page, browser: Browser) {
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
  return phone
}

test('A missing P2 portrait is explained on both screens without copying P1', async ({
  page,
  browser,
}) => {
  await page.goto('/cn?song=52')
  const phone = await pairPhone(page, browser)
  await phone.evaluate(() => (document.body.dataset.missing = '2'))
  await button(phone, '开启摄像头').click()
  await expect(button(phone, '开始跟跳')).toBeEnabled(ready)
  await button(phone, '双人').click()
  await expect(page.getByText('P2 请站到画面右侧')).toBeVisible()
  await button(phone, '开始跟跳').click()
  await expect(scores(page).first()).not.toHaveText('00000')
  await finish(page)
  for (const screen of [page, phone]) {
    await expect(screen.getByText(/P2 未拍到清晰头像/)).toBeVisible()
    await expect(screen.getByAltText('P1 结算头像')).toBeVisible()
    await expect(screen.locator('img.portrait')).toHaveCount(1)
    await expect(screen.getByText(/秒后自动播放下一首/)).toBeVisible()
  }
  await phone.setViewportSize({ width: 320, height: 568 })
  await expect(button(phone, '结束连接')).toBeInViewport({ ratio: 1 })
  const overflow = await phone.locator('main').evaluate((el) => el.scrollHeight - el.clientHeight)
  expect(overflow).toBe(0)
  await phone.close()
})

test('Paired phone scores two dancers, then auto-detects a solo dancer on the next song', async ({
  page,
  browser,
}) => {
  test.setTimeout(120_000)
  await page.goto('/cn')
  await page.getByLabel('自动连播').uncheck()
  const phone = await pairPhone(page, browser)
  await button(phone, '开启摄像头').click()
  await expect(button(phone, '自动')).toHaveText('自动 · 2人', ready)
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
  await expect(phone.locator('img.portrait')).toHaveCount(2)
  await expect(page.locator('img.portrait')).toHaveCount(2)
  const photos = (screen: Page) =>
    screen
      .locator('img.portrait')
      .evaluateAll((images) => images.map((img) => img.getAttribute('src')))
  expect(await photos(page)).toEqual(await photos(phone))
  expect(await scoresOnPhone(phone)).toEqual(results.map(Number))
  await expect(phone.locator('video')).toHaveJSProperty('srcObject', null)
  await button(phone, '诊断记录').click()
  await expect(phone.getByLabel('本机记录')).toHaveValue(/自动 → 双人 · 检出 2 人 · 严格/)
  await expect(phone.getByLabel('本机记录')).toHaveValue(/P1 \d+ · P2 \d+/)
  await button(phone, '关闭记录').click()
  await phone.evaluate(() => (document.body.dataset.missing = '2'))
  await button(phone, '下一首').click()
  await expect(page.getByRole('heading', { name: songs[1].title })).toBeVisible()
  await expect(button(phone, '开始跟跳')).toBeEnabled(ready)
  await expect(button(phone, '自动')).toHaveText('自动 · 1人')
  await expect(button(page, '自动')).toHaveText('自动 · 1人')
  await button(phone, '开始跟跳').click()
  await expect(page.locator('.total')).toHaveCount(1)
  await expect(page.locator('.total')).not.toHaveText('00000')
  await expect(phone.locator('.pair-totals')).toHaveCount(0)
  await button(phone, '暂停').click()
  await phone.evaluate(() => {
    delete document.body.dataset.missing
  })
  await button(page, '重来').click()
  await expect(button(phone, '自动')).toHaveText('自动 · 2人', ready)
  await button(phone, '单人').click()
  await expect(button(page, '单人')).toHaveAttribute('aria-pressed', 'true')
  await button(phone, '开始跟跳').click()
  await expect(page.locator('.total')).toHaveCount(1)
  await expect(phone.locator('.pair-totals')).toHaveCount(0)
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
    await page.goto('/cn')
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
          window.setTimeout(update, 40)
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
    await expect(page.locator('.song-title')).toContainText(songs[0].title)
    await expect(page.locator('.pair-results')).toBeVisible({ timeout: 110_000 })
    const totals = (await page.locator('.pair-results .final-score').allTextContents()).map(Number)
    console.log('Synchronized dancers', totals)
    expect(totals).toHaveLength(2)
    expect(Math.min(...totals)).toBeGreaterThan(8500)
    expect(Math.abs(totals[1] - totals[0])).toBeLessThan(500)
    await button(page, '结束连播并关闭镜头').click()
    await expect(page.locator('video')).toHaveJSProperty('srcObject', null)
  })
}
