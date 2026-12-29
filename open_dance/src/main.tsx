import { createRoot } from 'react-dom/client'

import '@fontsource/barlow-condensed/latin-800-italic.css'
import '@fontsource/barlow-condensed/latin-900-italic.css'
import '@fontsource/space-grotesk/latin-700.css'
import './style.css'
import './duo.css'

import { locale } from './i18n'
import { Library } from './Library'
import { Phone } from './vision'

document.documentElement.lang = locale
const root = createRoot(document.getElementById('root')!)

function render() {
  const room = location.hash.match(/^#phone=([a-f0-9]{32})$/)?.[1]
  root.render(room ? <Phone key={room} room={room} /> : <Library />)
}

window.addEventListener('hashchange', render)
render()
