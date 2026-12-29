import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'

const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true })
const logo = (page: Page) => page.getByRole('link', { name: /^Open Dance/ })

test.use({ locale: 'zh-CN' })

test('English is the default and language links keep the selected song and favorites', async ({
  page,
}) => {
  await page.goto('/')
  await expect(page.locator('html')).toHaveAttribute('lang', 'en')
  await expect(button(page, 'Dance')).toBeVisible()
  await button(page, 'K-pop').click()
  await expect(page.locator('h1')).toHaveText('Cherry Circuit')
  await button(page, 'Add to favorites').click()
  await page.getByRole('link', { name: '中文' }).click()
  await expect(page).toHaveURL('/cn?song=51')
  await expect(page.locator('html')).toHaveAttribute('lang', 'zh-CN')
  await expect(button(page, '取消收藏')).toBeVisible()
  await page.reload()
  await expect(page.locator('h1')).toHaveText('Cherry Circuit')
  await page.getByRole('link', { name: 'English' }).click()
  await expect(page).toHaveURL('/?song=51')
  await expect(button(page, 'Remove from favorites')).toBeVisible()
  await button(page, 'How to play').click()
  await expect(page.getByRole('dialog')).toContainText('Mirror the coach')
  await button(page, 'Activity log').click()
  await expect(page.getByLabel('Local log')).toBeVisible()
})

for (const chinese of [false, true]) {
  const path = chinese ? '/cn' : '/'
  test(`Pairing and the practice logo use the current home route (${path})`, async ({ page }) => {
    await page.goto(path + '?song=51')
    await button(page, chinese ? '开始跳舞' : 'Dance').click()
    const qr = page.getByRole('link', { name: chinese ? '打开手机端' : 'Open phone camera' })
    await expect(qr).toHaveAttribute('href', new RegExp(path + '#phone=[a-f0-9]{32}$'))
    expect(new URL((await qr.getAttribute('href'))!).pathname).toBe(path)
    await expect(logo(page)).toHaveAttribute('href', path)
    await button(page, chinese ? '自由练习' : 'Practice').click()
    await expect(page.locator('.song-title b')).toHaveText('Cherry Circuit')
    await expect(page.locator('.song-title small')).toHaveText(
      chinese ? '自由练习 · 不计分' : 'Practice · No score',
    )
    for (const [width, height] of [
      [1366, 768],
      [844, 390],
      [390, 844],
      [320, 568],
    ]) {
      await page.setViewportSize({ width, height })
      await expect(logo(page)).toBeInViewport({ ratio: 1 })
      const layout = await page.locator('.hud').evaluate((header) => {
        const title = header.querySelector('.song-title b')!
        const rects = [...header.children].map((item) => item.getBoundingClientRect())
        return {
          clipped: title.scrollWidth > title.clientWidth + 1,
          overlap: rects.some((a, i) =>
            rects
              .slice(i + 1)
              .some(
                (b) =>
                  Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1 &&
                  Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1,
              ),
          ),
        }
      })
      expect(layout).toEqual({ clipped: false, overlap: false })
    }
    await button(page, chinese ? '暂停' : 'Pause').click()
    await expect(logo(page)).toBeVisible()
    await button(page, chinese ? '继续' : 'Resume').click()
    await expect(page.locator('.hud')).toBeVisible()
    if (chinese) await logo(page).press('Enter')
    else await logo(page).click()
    await expect(page).toHaveURL(path)
    await expect(page.locator('h1')).toHaveText('Sunset Rush')
    await expect(button(page, chinese ? '开始跳舞' : 'Dance')).toBeVisible()
    await expect(page.locator('.game')).toHaveCount(0)
    await expect(page.locator('audio')).toHaveJSProperty('paused', true)
  })
}

test('English moves, results, replay and loop practice share one language', async ({ page }) => {
  await page.goto('/')
  await button(page, 'Dance').click()
  await button(page, 'Demo').click()
  await expect(page.locator('.target strong')).toHaveText('Arms wide')
  await expect(page.locator('.target .move-tip')).toHaveText('Fingers together, palms forward.')
  await expect(page.locator('.parts')).toContainText('Right arm')
  await expect(page.locator('.song-title b')).toHaveText('Sunset Rush')
  await page.locator('audio').evaluate((player: HTMLAudioElement) => {
    player.currentTime = player.duration - 0.5
  })
  await expect(page.locator('.results')).toContainText('Demo score')
  await expect(logo(page)).toBeVisible()
  await button(page, 'Review').click()
  await expect(page.getByRole('dialog')).toContainText('Target pose')
  await button(page, 'Practice loop').click()
  const loop = page.getByRole('dialog', { name: 'Practice loop' })
  await expect(loop).toContainText('8-beat loop')
  await loop.getByRole('link', { name: /^Open Dance/ }).click()
  await expect(page.locator('h1')).toHaveText('Sunset Rush')
})

test('Leaving via the logo ends a paired session and releases the phone camera', async ({
  page,
  browser,
}) => {
  await page.goto('/?song=51')
  await page.getByLabel('Autoplay').uncheck()
  await button(page, 'Pair phone').click()
  const link = page.getByRole('link', { name: 'Open phone camera' })
  await expect(link).toHaveAttribute('href', /\/#phone=[a-f0-9]{32}$/)
  const phone = await browser.newPage({
    viewport: { width: 390, height: 844 },
    isMobile: true,
    hasTouch: true,
    permissions: ['camera'],
  })
  await phone.goto((await link.getAttribute('href'))!)
  await expect(logo(phone)).toHaveAttribute('href', '/')
  await button(phone, 'Enable camera').click()
  const video = phone.getByLabel('Mirror preview')
  await expect(button(phone, 'Start dancing')).toBeEnabled({ timeout: 40_000 })
  await expect(video).toBeVisible()
  const track = await video.evaluateHandle(
    (v: HTMLVideoElement) => (v.srcObject as MediaStream).getVideoTracks()[0],
  )
  await button(phone, 'Start dancing').click()
  await expect(page.locator('.hud')).toContainText('Cherry Circuit')
  await logo(page).click()
  await expect(page).toHaveURL('/')
  await expect(page.locator('h1')).toHaveText('Sunset Rush')
  await expect.poll(() => track.evaluate((camera) => camera.readyState)).toBe('ended')
  await logo(phone).click()
  await expect(phone).toHaveURL('/')
  await expect(button(phone, 'Dance')).toBeVisible()
  await phone.close()
})
