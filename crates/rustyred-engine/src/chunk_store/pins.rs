use std::collections::HashMap;
use std::time::Instant;

use super::RetainedChunkPin;
use crate::graph::error::{GraphStoreError, GraphStoreResult};
use crate::hash::Hash;

const MAX_RETAINED_OWNER_BYTES: usize = 256;

/// Process-local pins protected by the store's mutation lock.
#[derive(Debug, Default)]
pub(crate) struct ChunkPins {
    pending: HashMap<Hash, usize>,
    bound: HashMap<BindingKey, Binding>,
    claimed: HashMap<Hash, usize>,
}

#[derive(Debug, Eq, Hash, PartialEq)]
enum BindingKey {
    Publication(String),
    Retention(RetainedChunkPin),
}

#[derive(Debug)]
struct Binding {
    address: Hash,
    count: usize,
    retention: Option<Retention>,
}

#[derive(Debug)]
struct Retention {
    owner: String,
    deadline: Instant,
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
        let binding_key = BindingKey::Publication(key.to_owned());
        let bound = self.bound.get(&binding_key);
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
        self.bound.insert(
            binding_key,
            Binding {
                address,
                count,
                retention: None,
            },
        );
        Ok(())
    }

    pub(crate) fn release_bound(&mut self, address: Hash, key: &str) -> GraphStoreResult<bool> {
        let binding_key = BindingKey::Publication(key.to_owned());
        let Some(bound) = self.bound.get_mut(&binding_key) else {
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
            self.bound.remove(&binding_key);
        }
        Ok(true)
    }

    pub(crate) fn retain(
        &mut self,
        address: Hash,
        owner: &str,
        deadline: Instant,
    ) -> GraphStoreResult<RetainedChunkPin> {
        if owner.trim().is_empty() || owner.len() > MAX_RETAINED_OWNER_BYTES {
            return Err(GraphStoreError::new(
                "chunk_store_retained_pin_owner_invalid",
                format!("retained chunk owner must contain 1..={MAX_RETAINED_OWNER_BYTES} bytes"),
            ));
        }
        if deadline <= Instant::now() {
            return Err(GraphStoreError::new(
                "chunk_store_retained_pin_deadline_elapsed",
                "retained chunk deadline has already passed",
            ));
        }
        let pin = RetainedChunkPin::allocate()?;
        let retention = Retention {
            owner: owner.to_owned(),
            deadline,
        };
        self.bound.insert(
            BindingKey::Retention(pin),
            Binding {
                address,
                count: 1,
                retention: Some(retention),
            },
        );
        Ok(pin)
    }

    pub(crate) fn retained_address(
        &self,
        pin: RetainedChunkPin,
        owner: &str,
    ) -> GraphStoreResult<Hash> {
        let binding = self.retained_binding(pin, owner)?;
        match binding {
            Some((address, retention)) if Instant::now() < retention.deadline => Ok(address),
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
        Ok(self.bound.remove(&BindingKey::Retention(pin)).is_some())
    }

    fn retained_binding(
        &self,
        pin: RetainedChunkPin,
        owner: &str,
    ) -> GraphStoreResult<Option<(Hash, &Retention)>> {
        let Some(binding) = self.bound.get(&BindingKey::Retention(pin)) else {
            return Ok(None);
        };
        let retention = binding
            .retention
            .as_ref()
            .expect("retention binding owns a deadline");
        if retention.owner != owner {
            return Err(GraphStoreError::new(
                "chunk_store_retained_pin_owner_mismatch",
                "retained chunk pin belongs to a different owner",
            ));
        }
        Ok(Some((binding.address, retention)))
    }

    pub(crate) fn preserve_for_compaction(&mut self, keep: &mut impl Extend<Hash>) {
        let mut now = None;
        self.bound.retain(|_, binding| {
            binding
                .retention
                .as_ref()
                .is_none_or(|retention| retention.deadline > *now.get_or_insert_with(Instant::now))
        });
        keep.extend(self.pending.keys().copied());
        keep.extend(self.claimed.keys().copied());
        keep.extend(self.bound.values().map(|binding| binding.address));
    }

    pub(crate) fn anonymous_count(&self, address: Hash) -> usize {
        self.pending.get(&address).copied().unwrap_or(0)
    }

    pub(crate) fn bound_count(&self, address: Hash) -> GraphStoreResult<usize> {
        self.bound
            .values()
            .filter(|binding| binding.address == address && binding.retention.is_none())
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
