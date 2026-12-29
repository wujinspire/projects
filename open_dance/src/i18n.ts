const path = globalThis.location?.pathname
export const chinese = path === '/cn' || path === '/cn/' || path === '/cn.html'
export const home = chinese ? '/cn' : '/'
export const locale = chinese ? 'zh-CN' : 'en'

export function t(en: string, zh: string) {
  return chinese ? zh : en
}

export const gestureHelp = t(
  'Hands up to start · Cross to pause · Wave to skip',
  '举双手开始 · 交叉暂停 · 摆手换歌',
)
export const autoplayPaused = t('Autoplay paused', '连播已暂停')
export const autoplayToggle = (paused = false) =>
  paused ? t('Resume autoplay', '恢复连播') : t('Pause autoplay', '暂停连播')
export const startingIn = (seconds: number) => t(`Starting in ${seconds}s`, seconds + ' 秒后开始')
export const stepIn = t('Step into view to start the countdown', '站入画面后开始倒计时')
