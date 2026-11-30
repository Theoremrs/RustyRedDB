//! Read-only storage over an already selected and retained canonical journal.

use theorem_oplog::LogFile;

use super::{
    ensure_address, journal_io, load_chunk_at_with_bounds, scan_complete_snapshot, HashMap,
    MountDecodeBudget, RecordLocation, ScanMode, MAX_QUIESCENT_SNAPSHOT_CHUNKS,
};
use crate::chunk_store::{ChunkStore, CommitMeta, CommittedRoot};
use crate::graph::error::{GraphStoreError, GraphStoreResult};
use crate::hash::Hash;
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};

pub(crate) struct PortableJournal {
    source: Mutex<LogSource>,
    index: HashMap<Hash, RecordLocation>,
    root: Option<Hash>,
}

impl PortableJournal {
    pub(crate) fn open(
        source: Box<dyn LogFile>,
        length: u64,
        offset: u64,
        frames: usize,
        mount_decode_bytes: usize,
    ) -> GraphStoreResult<(Self, Option<CommittedRoot>)> {
        let mut source = LogCursor {
            file: source,
            length,
            position: 0,
        };
        let mut decode = MountDecodeBudget {
            limit: mount_decode_bytes,
            decoded: 0,
        };
        let scan = scan_complete_snapshot(
            &mut source,
            length,
            offset,
            ScanMode::InventoryCheck,
            frames.min(MAX_QUIESCENT_SNAPSHOT_CHUNKS),
            Some(&mut decode),
        )?;
        source.verify_length()?;
        let root = scan.committed.as_ref().map(|head| head.root);
        Ok((
            Self {
                source: Mutex::new(LogSource {
                    cursor: source,
                    mount_decode: Some(decode),
                }),
                index: scan.index,
                root,
            },
            scan.committed,
        ))
    }

    pub(crate) fn finish_mount(&self) -> GraphStoreResult<usize> {
        let mut source = self
            .source
            .lock()
            .map_err(|_| read_error("retained journal handle is poisoned"))?;
        let decode = source.mount_decode.take().expect("mount finishes once");
        Ok(decode.decoded)
    }

    fn read(&self, address: Hash, max_bytes: Option<usize>) -> GraphStoreResult<Option<Arc<[u8]>>> {
        let mut source = self
            .source
            .lock()
            .map_err(|_| read_error("retained journal handle is poisoned"))?;
        let LogSource {
            cursor,
            mount_decode,
        } = &mut *source;
        cursor.verify_length()?;
        let Some(location) = self.index.get(&address) else {
            return Ok(None);
        };
        let end = cursor.length;
        let bytes = load_chunk_at_with_bounds(
            cursor,
            location.offset,
            max_bytes,
            Some(end),
            mount_decode.as_mut(),
        )?;
        ensure_address(address, &bytes)?;
        Ok(Some(Arc::from(bytes)))
    }
}

impl ChunkStore for PortableJournal {
    fn get(&self, address: Hash) -> GraphStoreResult<Option<Arc<[u8]>>> {
        self.read(address, None)
    }

    fn get_bounded(&self, address: Hash, limit: usize) -> GraphStoreResult<Option<Arc<[u8]>>> {
        self.read(address, Some(limit))
    }

    fn has(&self, address: Hash) -> GraphStoreResult<bool> {
        Ok(self.get(address)?.is_some())
    }

    fn contains_address(&self, address: Hash) -> GraphStoreResult<bool> {
        Ok(self.index.contains_key(&address))
    }

    fn missing(&self, addresses: &[Hash]) -> GraphStoreResult<Vec<Hash>> {
        let mut result = Vec::new();
        for &address in addresses {
            if !self.has(address)? {
                result.push(address);
            }
        }
        Ok(result)
    }

    fn write(&self, _chunks: &[(Hash, &[u8])]) -> GraphStoreResult<()> {
        Err(read_only())
    }

    fn commit(&self, _root: Hash, _meta: CommitMeta) -> GraphStoreResult<Hash> {
        Err(read_only())
    }

    fn read_root(&self) -> GraphStoreResult<Option<Hash>> {
        Ok(self.root)
    }
}

struct LogSource {
    cursor: LogCursor,
    mount_decode: Option<MountDecodeBudget>,
}

struct LogCursor {
    file: Box<dyn LogFile>,
    length: u64,
    position: u64,
}

impl LogCursor {
    fn verify_length(&self) -> GraphStoreResult<()> {
        let current = self
            .file
            .len()
            .map_err(|error| journal_io("stat retained journal", io::Error::other(error)))?;
        if current != self.length {
            return Err(read_error("retained journal length changed"));
        }
        Ok(())
    }
}

impl Read for LogCursor {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let available = self.length.saturating_sub(self.position);
        let count = buffer
            .len()
            .min(usize::try_from(available).unwrap_or(usize::MAX));
        if count > 0 {
            self.file
                .read_exact_at(self.position, &mut buffer[..count])
                .map_err(io::Error::other)?;
            self.position += count as u64;
        }
        Ok(count)
    }
}

impl Seek for LogCursor {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let position = match from {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::End(displacement) => self.length.checked_add_signed(displacement),
            SeekFrom::Current(displacement) => self.position.checked_add_signed(displacement),
        };
        self.position = position.ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.position)
    }
}

fn read_error(message: &'static str) -> GraphStoreError {
    GraphStoreError::new("rr_snapshot_source_changed", message)
}

fn read_only() -> GraphStoreError {
    GraphStoreError::new(
        "rr_read_only_database",
        "database is open read-only and refuses writes",
    )
}
