import { expect, test } from '@playwright/test'

import songs from '../src/tracks.json' with { type: 'json' }

test('Every song has a decodable cover and playable preview', async ({ page }) => {
  test.setTimeout(30_000 + songs.length * 15_000)
  await page.goto('/cn')
  const sources = new Set<string>()
  const player = page.locator('audio')
  const next = page.getByRole('button', { name: '下一页' }).first()
  const preview = page.getByRole('button', { name: '试听' })
  await expect(preview).toBeVisible()

  for (const song of songs) {
    await test.step(song.title, async () => {
      const tile = page
        .getByRole('button')
        .filter({ has: page.getByText(song.title, { exact: true }) })
      if (!(await tile.count())) await next.click()
      await tile.scrollIntoViewIfNeeded()
      await tile.locator('img').evaluate((cover: HTMLImageElement) => cover.decode())
      await tile.click()
      await expect(page.getByRole('heading', { level: 1 })).toHaveText(song.title)
      const src = await player.evaluate((a: HTMLAudioElement) => a.src)
      expect(sources.has(src)).toBe(false)
      sources.add(src)
      await preview.click()
      await expect
        .poll(() => player.evaluate((a: HTMLAudioElement) => a.currentTime))
        .toBeGreaterThan(0)
      const duration = await player.evaluate((a: HTMLAudioElement) => a.duration)
      expect(Math.abs(duration - song.duration)).toBeLessThan(0.5)
      await page.getByRole('button', { name: '暂停', exact: true }).click()
    })
  }
})
