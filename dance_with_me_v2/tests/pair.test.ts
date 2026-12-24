import assert from 'node:assert/strict'
import test from 'node:test'

import { pair } from '../api/pair'

const room = 'abc01234'.repeat(4)
const sdp = 'v=0\r\nm=application 9 UDP/DTLS/SCTP webrtc-datachannel'

const post = (body: string) =>
  pair(
    new Request('http://localhost/api/pair', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body,
    }),
  )

test('Pairing rejects invalid payloads and media offers', async () => {
  for (const body of [
    '{',
    'null',
    '{}',
    JSON.stringify({ room, type: 'offer', sdp: 'v=0\r\nm=video' }),
    JSON.stringify({ room, type: 'offer', sdp: sdp + '\r\nm=audio 9 RTP/AVP 0' }),
  ]) {
    assert.equal((await post(body)).status, 400)
  }
  assert.equal((await post('x'.repeat(12_001))).status, 413)
})

test('Two sides exchange only the signal for their own room', async () => {
  const get = (room: string, type: string) =>
    post(JSON.stringify({ room, type })).then((r) => r.json())
  assert.equal(await get(room, 'offer'), null)
  assert.ok((await post(JSON.stringify({ room, type: 'offer', sdp }))).ok)
  assert.equal(await get(room, 'offer'), sdp)
  assert.equal(await get(room, 'answer'), null)
  assert.equal(await get('0123abcd'.repeat(4), 'offer'), null)
})
