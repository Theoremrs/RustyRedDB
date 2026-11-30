import { execFile } from 'node:child_process'
import { copyFile, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const run = promisify(execFile)
export const canonicalPackageRoute = '/canonical-package/'

export async function installCanonicalPackage(source) {
  const consumer = await mkdtemp(join(tmpdir(), 'rustyred-canonical-oracle-'))
  const cleanup = () => rm(consumer, { recursive: true, force: true })
  try {
    const { stdout } = await run('npm', ['pack', '--json', '--pack-destination', consumer], { cwd: source })
    const [{ filename }] = JSON.parse(stdout)
    await writeFile(join(consumer, 'package.json'), '{"private":true,"type":"module"}\n')
    await run('npm', ['install', '--offline', '--ignore-scripts', '--no-audit', '--no-fund',
      '--no-package-lock', join(consumer, filename)], { cwd: consumer })
    const { stdout: entryUrl } = await run(process.execPath, ['--input-type=module', '--eval', `
      import init, { CanonicalSnapshot } from '@rustyreddb/browser/canonical'
      if (typeof init !== 'function' || typeof CanonicalSnapshot.openExisting !== 'function') {
        throw new Error('installed canonical package export is incomplete')
      }
      console.log(import.meta.resolve('@rustyreddb/browser/canonical'))
    `], { cwd: consumer })
    await copyFile(new URL('./canonical-types.ts', import.meta.url), join(consumer, 'consumer.ts'))
    const tsc = fileURLToPath(import.meta.resolve('typescript/lib/tsc.js'))
    await run(process.execPath, [tsc, '--noEmit', '--strict', '--module', 'nodenext',
      '--target', 'esnext', 'consumer.ts'], { cwd: consumer })
    const installed = join(consumer, 'node_modules', '@rustyreddb', 'browser')
    const entry = canonicalPackageRoute + relative(installed, fileURLToPath(entryUrl.trim()))
    return { installed, entry, cleanup }
  } catch (error) {
    await cleanup()
    throw error
  }
}

export async function verifyCanonicalSnapshot(page, path, entry, check) {
  const bytes = [...await readFile(path)]
  const result = await page.evaluate(async ({ bytes, entry }) => {
    const root = await navigator.storage.getDirectory()
    const directory = 'canonical-oracle'
    const selected = 'selected.RR'
    const dir = await root.getDirectoryHandle(directory, { create: true })
    const write = async (name, bytes) => {
      const file = await dir.getFileHandle(name, { create: true })
      const writer = await file.createWritable()
      await writer.write(new Uint8Array(bytes))
      await writer.close()
    }
    const read = async (name) => {
      const file = await (await dir.getFileHandle(name)).getFile()
      return [...new Uint8Array(await file.arrayBuffer())]
    }
    const absent = async (parent, getter, name) => {
      try {
        await parent[getter](name)
        return false
      } catch (error) {
        return error.name === 'NotFoundError'
      }
    }
    const createWorker = () => new Worker(`/oracle/canonical-worker.js?entry=${encodeURIComponent(entry)}`, { type: 'module' })
    const call = (worker, request) => new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error('canonical worker timed out')), 10_000)
      worker.addEventListener('message', ({ data }) => {
        clearTimeout(timeout)
        resolve(data)
      }, { once: true })
      worker.postMessage(request)
    })
    const limits = { sourceBytes: 1 << 20, frames: 256, mountDecodeBytes: 4 << 20, stateBytes: 64 << 10, pointBytes: 64 << 10 }
    const open = (worker, file = selected, budgets = limits, dir = directory) =>
      call(worker, { op: 'open', directory: dir, file, limits: budgets })
    await write(selected, bytes)
    await write('empty.RR', bytes.slice(0, 4096))
    await write('foreign.RR', new Uint8Array(4096))
    await write('torn.RR', [...bytes, 0xff])
    const worker = createWorker()
    const other = createWorker()
    try {
      const mounted = await open(worker)
      const busy = await open(other)
      const row = await call(worker, { op: 'getNode', id: 'canonical-node' })
      const missing = await call(worker, { op: 'getNode', id: 'missing-node' })
      await call(worker, { op: 'close' })
      const empty = await open(worker, 'empty.RR')
      const emptyBusy = await open(other, 'empty.RR')
      await call(worker, { op: 'close' })
      const zeroOpen = await open(worker, selected, { ...limits, pointBytes: 0 })
      const zeroRead = await call(worker, { op: 'getNode', id: 'canonical-node' })
      await call(worker, { op: 'close' })
      const small = await open(worker, selected, { ...limits, sourceBytes: bytes.length - 1 })
      const frames = await open(worker, selected, { ...limits, frames: 0 })
      const exactDecode = await open(worker, selected, { ...limits, mountDecodeBytes: mounted.value.mountDecodedBytes })
      await call(worker, { op: 'close' })
      const shortDecode = await open(worker, selected, { ...limits, mountDecodeBytes: mounted.value.mountDecodedBytes - 1 })
      const badLimits = await open(worker, selected, { ...limits, sourceBytes: -1 })
      const foreign = await open(worker, 'foreign.RR')
      const torn = await open(worker, 'torn.RR')
      const missingFile = await open(worker, 'absent.RR')
      const missingDir = await open(worker, selected, limits, 'absent-canonical-directory')
      const selectedAfter = await read(selected)
      const tornAfter = await read('torn.RR')
      return {
        mounted, busy, row, missing, empty, emptyBusy, zeroOpen, zeroRead, small, frames, exactDecode, shortDecode, badLimits, foreign, torn,
        missingFile, missingDir, selectedAfter, tornAfter,
        fileAbsent: await absent(dir, 'getFileHandle', 'absent.RR'),
        directoryAbsent: await absent(root, 'getDirectoryHandle', 'absent-canonical-directory'),
      }
    } finally {
      worker.terminate()
      other.terminate()
    }
  }, { bytes, entry })
  const exact = (a, b) => a.length === b.length && a.every((byte, i) => byte === b[i])
  const basis = result.mounted.value
  check('canonical OPFS mount preserves a physical and logical basis',
    basis?.transaction === '3' && /^sha256:[0-9a-f]{64}$/.test(basis.physicalCommit)
      && /^sha256:[0-9a-f]{64}$/.test(basis.catalogRoot)
      && /^sha256:[0-9a-f]{64}$/.test(basis.logicalRoot)
      && /^sha256:[0-9a-f]{64}$/.test(basis.payloadRoot),
    { mountMs: result.mounted.elapsedMs, sourceBytes: bytes.length, mountDecodedBytes: basis?.mountDecodedBytes })
  check('canonical OPFS retained point reads and access handle',
    result.row.value?.properties.title === 'Retained canonical record'
      && result.missing.value === null && result.busy.code === 'rr_open_io'
      && result.empty.value?.physicalCommit === null && result.emptyBusy.code === 'rr_open_io',
    { pointMs: result.row.elapsedMs })
  check('canonical OPFS refuses source, frame and zero point budgets',
    result.zeroOpen.value?.transaction === '3' && result.zeroRead.code === 'chunk_read_bound_refused'
      && result.small.code === 'rr_snapshot_source_limit' && result.frames.code === 'chunk_store_snapshot_frame_limit'
      && result.badLimits.code === 'invalid_arguments')
  check('canonical OPFS charges compressed frames at the exact mount decode threshold',
    basis?.mountDecodedBytes > bytes.length
      && result.exactDecode.value?.mountDecodedBytes === basis?.mountDecodedBytes
      && result.shortDecode.code === 'rr_snapshot_mount_decode_limit')
  check('canonical OPFS leaves refused input and absent paths intact',
    result.foreign.code === 'rr_not_a_database' && result.torn.code === 'chunk_store_inventory_torn_tail'
      && result.missingFile.code === 'rr_open_io' && result.missingDir.code === 'rr_open_io'
      && result.fileAbsent && result.directoryAbsent
      && exact(result.selectedAfter, bytes) && exact(result.tornAfter, [...bytes, 0xff]))
}
