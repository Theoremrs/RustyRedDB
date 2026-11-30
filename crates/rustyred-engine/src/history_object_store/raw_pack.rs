//! An optional immutable layout for raw History chunks. Both the pack and its
//! index use the existing content-addressed object namespace. Publishing them
//! creates no accepted database head.
use super::{
    GraphStoreError, GraphStoreResult, Hash, PublishByChunkHash, S3CompatibleChunkPublisher,
};
use std::ops::Range;

const HEADER: &[u8; 8] = b"RRPACKI\x01";
const PREFIX_BYTES: usize = 8 + 32 + 4;
const ENTRY_BYTES: usize = 32 + 8;
const MAX_CHUNKS: usize = 4096;
const MAX_PACK_BYTES: usize = 64 * 1024 * 1024;
const MAX_INDEX_BYTES: usize = PREFIX_BYTES + MAX_CHUNKS * ENTRY_BYTES;
const MAX_PREFETCH_CHUNKS: usize = 64;

fn invalid(message: &'static str) -> GraphStoreError {
    GraphStoreError::new("history_pack_invalid", message)
}

fn budget() -> GraphStoreError {
    GraphStoreError::new(
        "history_pack_limit",
        "raw pack operation exceeds its count or byte budget",
    )
}

/// A verified version-one index of contiguous raw chunks in logical digest order.
/// Its content address is stored by the owning manifest, outside this object store.
#[derive(Debug, PartialEq, Eq)]
pub struct RawPackIndex {
    pack: Hash,
    entries: Vec<(Hash, Range<u64>)>,
}

impl RawPackIndex {
    fn decode(bytes: &[u8]) -> GraphStoreResult<Self> {
        if bytes.len() < PREFIX_BYTES || !bytes.starts_with(HEADER) {
            return Err(invalid("missing or unsupported raw pack index header"));
        }
        let pack = Hash::from_bytes(
            bytes[8..40]
                .try_into()
                .map_err(|_| invalid("invalid pack digest"))?,
        );
        let count = u32::from_le_bytes(
            bytes[40..44]
                .try_into()
                .map_err(|_| invalid("invalid count"))?,
        ) as usize;
        if count == 0 || count > MAX_CHUNKS || bytes.len() != PREFIX_BYTES + count * ENTRY_BYTES {
            return Err(invalid("invalid raw pack entry count or index length"));
        }
        let mut entries = Vec::with_capacity(count);
        let mut offset = 0_u64;
        for entry in bytes[PREFIX_BYTES..].chunks_exact(ENTRY_BYTES) {
            let (address, size) = entry.split_at(32);
            let address = Hash::from_bytes(
                address
                    .try_into()
                    .map_err(|_| invalid("invalid chunk digest"))?,
            );
            let size = u64::from_le_bytes(
                size.try_into()
                    .map_err(|_| invalid("invalid chunk length"))?,
            );
            if entries
                .last()
                .is_some_and(|(previous, _)| *previous >= address)
            {
                return Err(invalid("raw pack chunk digests must be unique and sorted"));
            }
            let end = offset
                .checked_add(size)
                .filter(|end| *end <= MAX_PACK_BYTES as u64)
                .ok_or_else(budget)?;
            entries.push((address, offset..end));
            offset = end;
        }
        Ok(Self { pack, entries })
    }

    /// Physical pack address. The logical address continues to identify each chunk.
    pub fn pack_address(&self) -> Hash {
        self.pack
    }

    /// Locate one logical chunk without fetching any pack bytes.
    pub fn range(&self, address: Hash) -> Option<Range<u64>> {
        let index = self
            .entries
            .binary_search_by_key(&address, |entry| entry.0)
            .ok()?;
        Some(self.entries[index].1.clone())
    }
}

impl S3CompatibleChunkPublisher {
    /// Create or verify one raw pack and its immutable index. Inputs are bounded
    /// to 4096 chunks and 64 MiB including duplicates. Input order and repeated
    /// copies of a chunk yield the same addresses. A partial upload can safely
    /// be retried with the same inputs; the manifest owner selects acceptance.
    pub async fn publish_raw_pack(&self, chunks: &[&[u8]]) -> GraphStoreResult<Hash> {
        if chunks.is_empty() || chunks.len() > MAX_CHUNKS {
            return Err(budget());
        }
        let mut total = 0_usize;
        let mut ordered = Vec::with_capacity(chunks.len());
        for &bytes in chunks {
            total = total
                .checked_add(bytes.len())
                .filter(|n| *n <= MAX_PACK_BYTES)
                .ok_or_else(budget)?;
            ordered.push((Hash::of(bytes), bytes));
        }
        ordered.sort_unstable_by_key(|(address, _)| *address);
        ordered.dedup_by_key(|(address, _)| *address);
        let mut body = Vec::with_capacity(total);
        for (_, bytes) in &ordered {
            body.extend_from_slice(bytes);
        }
        let pack = Hash::of(&body);
        self.put_if_absent(pack, &body).await?;
        drop(body);

        let mut index = Vec::with_capacity(PREFIX_BYTES + ordered.len() * ENTRY_BYTES);
        index.extend_from_slice(HEADER);
        index.extend_from_slice(pack.as_bytes());
        index.extend_from_slice(&(ordered.len() as u32).to_le_bytes());
        for (address, bytes) in ordered {
            index.extend_from_slice(address.as_bytes());
            index.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        }
        let address = Hash::of(&index);
        self.put_if_absent(address, &index).await?;
        Ok(address)
    }

    /// Resolve the index named by a retained manifest. A missing index returns
    /// `None`; wrong hashes, unsupported headers and excessive lengths fail closed.
    pub async fn load_raw_pack(&self, address: Hash) -> GraphStoreResult<Option<RawPackIndex>> {
        self.get_verified_bounded(address, MAX_INDEX_BYTES)
            .await?
            .as_deref()
            .map(RawPackIndex::decode)
            .transpose()
    }

    /// Read exactly the requested logical chunks from this namespace, in caller
    /// order, with at most 64 range requests. Check the whole batch budget
    /// before issuing any I/O. A missing referenced pack is an integrity error.
    pub async fn prefetch_raw_pack(
        &self,
        index: &RawPackIndex,
        chunks: &[Hash],
        max_bytes: usize,
    ) -> GraphStoreResult<Vec<Vec<u8>>> {
        if chunks.len() > MAX_PREFETCH_CHUNKS {
            return Err(budget());
        }
        let mut remaining = max_bytes.min(MAX_PACK_BYTES);
        let mut ranges = Vec::with_capacity(chunks.len());
        for address in chunks {
            let range = index
                .range(*address)
                .ok_or_else(|| invalid("chunk absent from accepted raw pack index"))?;
            let length = usize::try_from(range.end - range.start).map_err(|_| budget())?;
            remaining = remaining.checked_sub(length).ok_or_else(budget)?;
            ranges.push(range);
        }
        let mut result = Vec::with_capacity(chunks.len());
        for (&address, range) in chunks.iter().zip(ranges) {
            let data = self
                .get_verified_range(index.pack, range, address, max_bytes)
                .await?
                .ok_or_else(|| invalid("referenced raw pack is missing"))?;
            result.push(data);
        }
        Ok(result)
    }
}
