import init, { CanonicalSnapshot } from '@rustyreddb/browser/canonical'

export async function readCanonicalNode(
  directory: string,
  filename: string,
  id: string,
): Promise<string> {
  await init()
  const snapshot: CanonicalSnapshot = await CanonicalSnapshot.openExisting(directory, filename, JSON.stringify({
    sourceBytes: 1 << 20,
    frames: 256,
    mountDecodeBytes: 4 << 20,
    stateBytes: 64 << 10,
    pointBytes: 64 << 10,
  }))
  try {
    return snapshot.getNode(id)
  } finally {
    snapshot.free()
  }
}
