use std::collections::{BTreeMap, HashMap};

use super::{RetainedChunkDeadline, RetainedChunkPin};
use crate::graph::error::{GraphStoreError, GraphStoreResult};
use crate::hash::Hash;

const MAX_RETAINED_OWNER_BYTES: usize = 256;
pub(super) const MAX_RETAINED_CHUNK_PINS: usize = 1024;

/// Process-local pins protected by the store's mutation lock.
#[derive(Debug, Default)]
pub(crate) struct ChunkPins {
    pending: HashMap<Hash, usize>,
    bound: HashMap<String, PublicationBinding>,
    claimed: HashMap<Hash, usize>,
    retained: BTreeMap<RetainedChunkPin, Retention>,
}

#[derive(Debug)]
struct PublicationBinding {
    address: Hash,
    count: usize,
}

#[derive(Debug)]
struct Retention {
    address: Hash,
    owner: String,
}

impl ChunkPins {
    pub(crate) fn pin_pending(&mut self, address: Hash) -> GraphStoreResult<()> {
        increment_pin_count(&mut self.pending, address)
    }

    pub(crate) fn unpin_pending(&mut self, address: Hash) -> GraphStoreResult<()> {
        decrement_pin_count(&mut self.pending, address, "pending")
    }

    pub(crate) fn claim(&mut self, address: Hash) -> GraphStoreResult<()> {
        increment_pin_count(&mut self.claimed, address)
    }

    pub(crate) fn release_claim(&mut self, address: Hash) -> GraphStoreResult<()> {
        decrement_pin_count(&mut self.claimed, address, "claimed")
    }

    pub(crate) fn bind_pending(&mut self, address: Hash, key: &str) -> GraphStoreResult<()> {
        let bound = self.bound.get(key);
        if let Some(bound) = bound {
            if bound.address != address {
                return Err(GraphStoreError::new(
                    "chunk_store_publication_key_address_conflict",
                    format!(
                        "publication key {key:?} is already bound to {}, not {address}",
                        bound.address
                    ),
                ));
            }
        }
        if self.anonymous_count(address) == 0 {
            return Err(GraphStoreError::new(
                "chunk_store_pending_pin_missing",
                format!("address {address} has no anonymous pending pin to bind as {key:?}"),
            ));
        }
        let count = bound
            .map_or(0, |bound| bound.count)
            .checked_add(1)
            .ok_or_else(pin_count_overflow)?;
        self.unpin_pending(address)?;
        if let Some(bound) = self.bound.get_mut(key) {
            bound.count = count;
        } else {
            self.bound
                .insert(key.to_owned(), PublicationBinding { address, count });
        }
        Ok(())
    }

    pub(crate) fn release_bound(&mut self, address: Hash, key: &str) -> GraphStoreResult<bool> {
        let Some(bound) = self.bound.get_mut(key) else {
            return Ok(false);
        };
        if bound.address != address {
            return Err(GraphStoreError::new(
                "chunk_store_pending_pin_address_mismatch",
                format!(
                    "publication key {key:?} is bound to {}, not {address}",
                    bound.address
                ),
            ));
        }
        bound.count -= 1;
        if bound.count == 0 {
            self.bound.remove(key);
        }
        Ok(true)
    }

    pub(crate) fn retain(
        &mut self,
        address: Hash,
        owner: &str,
        deadline: RetainedChunkDeadline,
    ) -> GraphStoreResult<RetainedChunkPin> {
        self.retain_at(address, owner, deadline, RetainedChunkDeadline::now())
    }

    fn retain_at(
        &mut self,
        address: Hash,
        owner: &str,
        deadline: RetainedChunkDeadline,
        now: RetainedChunkDeadline,
    ) -> GraphStoreResult<RetainedChunkPin> {
        if owner.trim().is_empty() || owner.len() > MAX_RETAINED_OWNER_BYTES {
            return Err(GraphStoreError::new(
                "chunk_store_retained_pin_owner_invalid",
                format!("retained chunk owner must contain 1..={MAX_RETAINED_OWNER_BYTES} bytes"),
            ));
        }
        if deadline <= now {
            return Err(GraphStoreError::new(
                "chunk_store_retained_pin_deadline_elapsed",
                "retained chunk deadline has already passed",
            ));
        }
        self.reap_expired(now);
        if self.retained.len() >= MAX_RETAINED_CHUNK_PINS {
            return Err(GraphStoreError::new(
                "chunk_store_retained_pin_limit",
                format!("store has {MAX_RETAINED_CHUNK_PINS} active retained chunk pins"),
            ));
        }
        let pin = RetainedChunkPin::allocate(deadline)?;
        self.retained.insert(
            pin,
            Retention {
                address,
                owner: owner.to_owned(),
            },
        );
        Ok(pin)
    }

    fn reap_expired(&mut self, now: RetainedChunkDeadline) {
        while self
            .retained
            .first_key_value()
            .is_some_and(|(pin, _)| pin.deadline <= now)
        {
            self.retained.pop_first();
        }
    }

    pub(crate) fn retained_address(
        &self,
        pin: RetainedChunkPin,
        owner: &str,
    ) -> GraphStoreResult<Hash> {
        match self.retained_binding(pin, owner)? {
            Some(retention) if RetainedChunkDeadline::now() < pin.deadline => Ok(retention.address),
            _ => Err(GraphStoreError::new(
                "chunk_store_retained_pin_inactive",
                "retained chunk pin is expired or absent",
            )),
        }
    }

    pub(crate) fn release_retained(
        &mut self,
        pin: RetainedChunkPin,
        owner: &str,
    ) -> GraphStoreResult<bool> {
        if self.retained_binding(pin, owner)?.is_none() {
            return Ok(false);
        }
        Ok(self.retained.remove(&pin).is_some())
    }

    fn retained_binding(
        &self,
        pin: RetainedChunkPin,
        owner: &str,
    ) -> GraphStoreResult<Option<&Retention>> {
        let Some(retention) = self.retained.get(&pin) else {
            return Ok(None);
        };
        if retention.owner != owner {
            return Err(GraphStoreError::new(
                "chunk_store_retained_pin_owner_mismatch",
                "retained chunk pin belongs to a different owner",
            ));
        }
        Ok(Some(retention))
    }

    pub(crate) fn preserve_for_compaction(&mut self, keep: &mut impl Extend<Hash>) {
        if !self.retained.is_empty() {
            self.reap_expired(RetainedChunkDeadline::now());
        }
        keep.extend(self.pending.keys().copied());
        keep.extend(self.claimed.keys().copied());
        keep.extend(self.bound.values().map(|binding| binding.address));
        keep.extend(self.retained.values().map(|retention| retention.address));
    }

    pub(crate) fn anonymous_count(&self, address: Hash) -> usize {
        self.pending.get(&address).copied().unwrap_or(0)
    }

    pub(crate) fn bound_count(&self, address: Hash) -> GraphStoreResult<usize> {
        self.bound
            .values()
            .filter(|binding| binding.address == address)
            .try_fold(0usize, |count, binding| {
                count
                    .checked_add(binding.count)
                    .ok_or_else(pin_count_overflow)
            })
    }

    pub(crate) fn pending_count(&self, address: Hash) -> GraphStoreResult<usize> {
        self.anonymous_count(address)
            .checked_add(self.bound_count(address)?)
            .ok_or_else(pin_count_overflow)
    }

    pub(crate) fn claimed_count(&self, address: Hash) -> usize {
        self.claimed.get(&address).copied().unwrap_or(0)
    }

    pub(crate) fn ordinary_count(&self, address: Hash) -> GraphStoreResult<usize> {
        self.pending_count(address)?
            .checked_add(self.claimed_count(address))
            .ok_or_else(pin_count_overflow)
    }
}

pub(crate) fn validate_publication_key(key: &str) -> GraphStoreResult<()> {
    if key.trim().is_empty() {
        return Err(GraphStoreError::new(
            "chunk_store_publication_key_invalid",
            "in-flight publication key must be non-empty",
        ));
    }
    Ok(())
}

pub(crate) fn retained_chunk_missing(address: Hash) -> GraphStoreError {
    GraphStoreError::new(
        "chunk_store_retained_chunk_missing",
        format!("retained chunk {address} is absent"),
    )
}

fn pin_count_overflow() -> GraphStoreError {
    GraphStoreError::new(
        "chunk_store_pin_count_overflow",
        "in-flight chunk pin reference count overflowed",
    )
}

fn increment_pin_count(pins: &mut HashMap<Hash, usize>, address: Hash) -> GraphStoreResult<()> {
    let count = pins.entry(address).or_default();
    *count = count.checked_add(1).ok_or_else(pin_count_overflow)?;
    Ok(())
}

fn decrement_pin_count(
    pins: &mut HashMap<Hash, usize>,
    address: Hash,
    state: &str,
) -> GraphStoreResult<()> {
    let count = pins.get_mut(&address).ok_or_else(|| {
        GraphStoreError::new(
            "chunk_store_pin_underflow",
            format!("address {address} has no {state} in-flight pin to release"),
        )
    })?;
    *count -= 1;
    if *count == 0 {
        pins.remove(&address);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn retained_chunk_pins_reap_on_acquisition_without_compaction() {
        let mut pins = ChunkPins::default();
        let address = Hash::of(b"steady retention");
        let start = RetainedChunkDeadline::now();
        let step = Duration::from_millis(1);
        let mut previous = pins
            .retain_at(address, "reader", start + step, start)
            .unwrap();
        for sequence in 1..=4096 {
            let now = start + sequence * step;
            let next = pins.retain_at(address, "reader", now + step, now).unwrap();
            assert!(!pins.release_retained(previous, "reader").unwrap());
            assert_eq!(pins.retained.len(), 1);
            previous = next;
        }
        assert!(pins.release_retained(previous, "reader").unwrap());
    }
}
