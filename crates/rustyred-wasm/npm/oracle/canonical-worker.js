const entry = new URL(import.meta.url).searchParams.get('entry')
const binding = import(entry)

let snapshot
addEventListener('message', async ({ data }) => {
  try {
    const { default: init, CanonicalSnapshot } = await binding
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
