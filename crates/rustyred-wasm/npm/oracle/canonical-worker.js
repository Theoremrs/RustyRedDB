import init, { CanonicalSnapshot } from '../pkg/rustyred_wasm.js'

let snapshot
addEventListener('message', async ({ data }) => {
  try {
    if (data.op === 'open') await init()
    const start = performance.now()
    let value
    switch (data.op) {
      case 'open':
        snapshot = await CanonicalSnapshot.openExisting(data.directory, data.file, JSON.stringify(data.limits))
        value = JSON.parse(snapshot.basis())
        break
      case 'getNode':
        value = JSON.parse(snapshot.getNode(data.id))
        break
      case 'close':
        snapshot.free()
        snapshot = undefined
        break
      default:
        throw new Error(`unknown canonical oracle operation ${data.op}`)
    }
    postMessage({ value, elapsedMs: performance.now() - start })
  } catch (error) {
    postMessage({ code: error.code, message: error.message })
  }
})
