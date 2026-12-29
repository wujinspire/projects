import { home, t } from './i18n'

export function Logo() {
  const title = t('Back to home', '返回主页')
  return (
    <a className="logo" href={home} aria-label={'Open Dance · ' + title} title={title}>
      <img src="/beat.svg" alt="" />
      <span>
        Open <b>Dance</b>
      </span>
    </a>
  )
}
