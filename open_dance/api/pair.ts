import { getCache } from '@vercel/functions'

const local = new Map<string, string>()

export async function pair(request: Request): Promise<Response> {
  if (request.method !== 'POST' || request.headers.get('content-type') !== 'application/json') {
    return new Response(null, { status: 405 })
  }
  const raw = await request.arrayBuffer()
  if (raw.byteLength > 12000) return new Response(null, { status: 413 })
  const { room, type, sdp } = (await new Response(raw).json().catch(() => null)) ?? {}
  if (
    typeof room !== 'string' ||
    !/^[a-f0-9]{32}$/.test(room) ||
    !['offer', 'answer'].includes(type)
  ) {
    return new Response(null, { status: 400 })
  }
  const key = 'open-dance-' + room + '-' + type
  const cache = process.env.VERCEL ? getCache() : null
  if (sdp === undefined) {
    return Response.json(cache ? await cache.get(key) : (local.get(key) ?? null))
  }
  if (
    typeof sdp !== 'string' ||
    !sdp.startsWith('v=0') ||
    !/^m=application /m.test(sdp) ||
    /^m=(audio|video) /m.test(sdp)
  ) {
    return new Response(null, { status: 400 })
  }
  if (cache) await cache.set(key, sdp, { ttl: 120, name: 'open-dance-pairing' })
  else {
    local.set(key, sdp)
    setTimeout(() => local.delete(key), 120_000).unref()
  }
  return Response.json(true)
}

export default { fetch: pair }
