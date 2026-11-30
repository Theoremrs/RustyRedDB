//! Versioned named-axis TensorBlock values and a bounded shared-axis reference.

use std::mem::size_of;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{TensorBlockManifestLineage, TensorBlockPayloadStore, TensorBlockPublicationInput};
use crate::hash::Hash;
use crate::symbolic::canonical_json;
use crate::{GraphStoreError, GraphStoreResult};

// A dedicated family and version prefix reserves room for later TensorBlock
// codecs while leaving the bytes and identities of opaque manifests intact.
const NAMED_MANIFEST: &[u8] = b"rustyred.tensor-block.named\0";
const VERSION: u8 = 1;
const CELL_BYTES: usize = size_of::<f32>();

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorCellType {
    F32Le,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorIndexedAxis {
    pub name: String,
    pub extent: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorMappedAxis {
    pub name: String,
    /// The exact support in increasing UTF-8 byte order. Each label has one
    /// complete indexed row. Omitted labels have no cells.
    pub labels: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NamedTensorAxes {
    pub indexed: TensorIndexedAxis,
    pub mapped: Option<TensorMappedAxis>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorNormalization {
    None,
    L2Unit,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorMetric {
    DotProduct,
    Cosine,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorEmbeddingSpace {
    /// The exact versioned model assumption used by TensorBlock publication.
    pub model_assumption: String,
    /// Content identity of the preprocessing definition.
    pub preprocessing: Hash,
    /// The declared producer normalization policy.
    pub normalization: TensorNormalization,
    pub metric: TensorMetric,
}

/// The manifest and payload retain the existing TensorBlock SHA-256 addresses.
/// V1 holds one positive indexed axis, optionally under a mapped row axis.
/// Cells are ordered first by mapped label bytes, then by increasing indexed
/// position. Each cell is a finite IEEE-754 f32 encoded as four little-endian
/// bytes. The payload hash preserves exact cell bits, including signed zero.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorManifestV1 {
    pub cell_type: TensorCellType,
    pub axes: NamedTensorAxes,
    /// An ordinary numeric tensor omits the embedding space.
    pub embedding_space: Option<TensorEmbeddingSpace>,
    pub payload: Hash,
    /// The existing TensorBlock lineage, in increasing manifest-edge order.
    pub lineage: Vec<TensorBlockManifestLineage>,
}

impl TensorManifestV1 {
    /// Encode the named TensorBlock family and version followed by canonical
    /// UTF-8 JSON. Use `content_hash_bytes` on the returned manifest bytes.
    pub fn to_bytes(&self) -> GraphStoreResult<Vec<u8>> {
        self.validate_definition()?;
        let value = serde_json::to_value(self).map_err(manifest_encoding)?;
        let canonical = canonical_json(&value).map_err(manifest_encoding)?;
        let mut bytes = Vec::with_capacity(NAMED_MANIFEST.len() + 1 + canonical.len());
        bytes.extend_from_slice(NAMED_MANIFEST);
        bytes.push(VERSION);
        bytes.extend_from_slice(canonical.as_bytes());
        Ok(bytes)
    }

    /// Decode and verify the exact canonical V1 bytes. Callers obtain bytes
    /// with their own size bound before calling this method.
    pub fn from_bytes(bytes: &[u8]) -> GraphStoreResult<Self> {
        let (version, json) = bytes
            .strip_prefix(NAMED_MANIFEST)
            .and_then(|body| body.split_first())
            .ok_or_else(|| {
                failure(
                    "tensor_manifest_unsupported",
                    "expected a named TensorBlock manifest",
                )
            })?;
        if *version != VERSION {
            return Err(failure(
                "tensor_manifest_unsupported",
                format!("unsupported named TensorBlock manifest version {version}"),
            ));
        }
        let manifest: Self = serde_json::from_slice(json).map_err(manifest_encoding)?;
        if manifest.to_bytes()? != bytes {
            return Err(failure(
                "tensor_manifest_encoding",
                "manifest bytes are not canonical",
            ));
        }
        Ok(manifest)
    }

    fn validate_definition(&self) -> GraphStoreResult<()> {
        let indexed = &self.axes.indexed;
        if indexed.extent == 0 || indexed.name.trim().is_empty() {
            return Err(failure(
                "tensor_shape_invalid",
                "the indexed axis requires a nonempty name and positive extent",
            ));
        }
        if let Some(mapped) = &self.axes.mapped {
            if mapped.name == indexed.name || mapped.name.trim().is_empty() {
                return Err(failure(
                    "tensor_shape_invalid",
                    "the mapped axis requires a distinct, nonempty name",
                ));
            }
            if mapped.labels.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(failure(
                    "tensor_shape_invalid",
                    "mapped labels must be unique and in UTF-8 byte order",
                ));
            }
        }
        if self.lineage.is_empty()
            || self.lineage.windows(2).any(|pair| pair[0] >= pair[1])
            || self.lineage.iter().any(|edge| {
                edge.content_id.trim().is_empty()
                    || edge.kind.trim().is_empty()
                    || edge.relation.trim().is_empty()
            })
        {
            return Err(failure(
                "invalid_tensor_manifest_lineage",
                "manifest lineage must contain complete sorted unique edges",
            ));
        }
        if self
            .embedding_space
            .as_ref()
            .is_some_and(|space| space.model_assumption.trim().is_empty())
        {
            return Err(failure(
                "tensor_space_invalid",
                "the embedding space requires a versioned model assumption",
            ));
        }
        Ok(())
    }

    fn layout(&self) -> GraphStoreResult<PayloadLayout> {
        let width = usize::try_from(self.axes.indexed.extent).map_err(|_| shape_overflow())?;
        let rows = self
            .axes
            .mapped
            .as_ref()
            .map_or(1, |axis| axis.labels.len());
        let cells = rows.checked_mul(width).ok_or_else(shape_overflow)?;
        let row_bytes = width.checked_mul(CELL_BYTES).ok_or_else(shape_overflow)?;
        let bytes = cells.checked_mul(CELL_BYTES).ok_or_else(shape_overflow)?;
        Ok(PayloadLayout {
            rows,
            cells,
            row_bytes,
            bytes,
        })
    }
}

struct PayloadLayout {
    rows: usize,
    cells: usize,
    row_bytes: usize,
    bytes: usize,
}

/// Per-evaluation bounds. The manifest size applies to each of the two
/// manifests. The byte and cell limits apply to both original payloads in
/// aggregate, including duplicate addresses. The row limit caps output rows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorReferenceLimits {
    pub max_manifest_bytes: usize,
    pub max_payload_bytes: usize,
    pub max_cells: usize,
    pub max_rows: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorDotScore {
    pub mapped_label: Option<String>,
    pub score: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorDotResult {
    pub mapped_axis: Option<String>,
    pub scores: Vec<TensorDotScore>,
}

/// Multiply and sum on the identical named indexed axis of both original
/// f32 tensors. The query has no mapped axis. Embeddings require identical
/// declared spaces with a dot-product metric. Each multiplication is in f64
/// and each f64 addition follows increasing indexed position, starting at
/// positive zero. Non-finite input or output is refused. Exact zero scores
/// have a positive sign. Mapped rows are returned in canonical label order.
///
/// The evaluator checks shape, space and aggregate read/work limits after
/// bounded manifest reads and before either payload fetch. It retains only
/// the two bounded payloads and bounded manifest/output allocations. It does
/// not decode a separate cell array or consult a derived index.
pub fn evaluate_tensor_dot_reference(
    store: &(impl TensorBlockPayloadStore + ?Sized),
    rows_manifest_id: &str,
    query_manifest_id: &str,
    limits: TensorReferenceLimits,
) -> GraphStoreResult<TensorDotResult> {
    let rows = read_manifest(store, rows_manifest_id, limits.max_manifest_bytes)?;
    let query = read_manifest(store, query_manifest_id, limits.max_manifest_bytes)?;
    if query.axes.mapped.is_some() || rows.axes.indexed != query.axes.indexed {
        return Err(failure(
            "tensor_axis_mismatch",
            "dot product requires the same indexed axis and a dense query",
        ));
    }
    if rows.embedding_space != query.embedding_space {
        return Err(failure("tensor_space_mismatch", "embedding spaces differ"));
    }
    if rows
        .embedding_space
        .as_ref()
        .is_some_and(|space| space.metric != TensorMetric::DotProduct)
    {
        return Err(failure(
            "tensor_metric_unsupported",
            "this reference evaluator requires a dot-product space",
        ));
    }
    let row_layout = rows.layout()?;
    let query_layout = query.layout()?;
    let cells = row_layout
        .cells
        .checked_add(query_layout.cells)
        .ok_or_else(shape_overflow)?;
    let bytes = row_layout
        .bytes
        .checked_add(query_layout.bytes)
        .ok_or_else(shape_overflow)?;
    if cells > limits.max_cells
        || bytes > limits.max_payload_bytes
        || row_layout.rows > limits.max_rows
    {
        return Err(failure(
            "tensor_reference_limit",
            format!(
                "evaluation requires {cells} cells, {bytes} payload bytes and {} output rows",
                row_layout.rows
            ),
        ));
    }
    let mut scores = Vec::new();
    scores.try_reserve_exact(row_layout.rows).map_err(|_| {
        failure(
            "tensor_reference_limit",
            "cannot allocate bounded tensor result",
        )
    })?;
    let row_payload = read_payload(store, rows.payload, &row_layout)?;
    let query_payload = read_payload(store, query.payload, &query_layout)?;
    let (mapped_axis, mut labels) = rows
        .axes
        .mapped
        .map_or((None, Vec::new().into_iter()), |axis| {
            (Some(axis.name), axis.labels.into_iter())
        });
    for row_bytes in row_payload.chunks_exact(row_layout.row_bytes) {
        let mut score = 0.0_f64;
        for (left, right) in cells_f32(row_bytes).zip(cells_f32(&query_payload)) {
            let product = f64::from(left) * f64::from(right);
            score += product;
        }
        if !score.is_finite() {
            return Err(failure(
                "tensor_dot_overflow",
                "dot product exceeded finite f64",
            ));
        }
        scores.push(TensorDotScore {
            mapped_label: labels.next(),
            score: if score == 0.0 { 0.0 } else { score },
        });
    }
    Ok(TensorDotResult {
        mapped_axis,
        scores,
    })
}

pub(super) fn validate_named_publication(
    input: &TensorBlockPublicationInput,
) -> GraphStoreResult<()> {
    if !input.manifest_bytes.starts_with(NAMED_MANIFEST) {
        return Ok(());
    }
    let manifest = TensorManifestV1::from_bytes(&input.manifest_bytes)?;
    if manifest.payload.to_prefixed() != input.payload_content_id {
        return Err(failure(
            "tensor_manifest_payload_mismatch",
            "named manifest and publication specify different payloads",
        ));
    }
    let mut publication_lineage = input.manifest_lineage.iter().collect::<Vec<_>>();
    publication_lineage.sort_unstable();
    if !manifest.lineage.iter().eq(publication_lineage) {
        return Err(failure(
            "tensor_manifest_lineage_mismatch",
            "named manifest and publication specify different lineage edges",
        ));
    }
    if manifest
        .embedding_space
        .as_ref()
        .is_some_and(|space| space.model_assumption != input.assumptions.embedding_model)
    {
        return Err(failure(
            "tensor_space_assumption_mismatch",
            "the named manifest model differs from the publication assumption",
        ));
    }
    validate_payload(&input.payload_bytes, &manifest.layout()?)
}

fn read_manifest(
    store: &(impl TensorBlockPayloadStore + ?Sized),
    id: &str,
    maximum: usize,
) -> GraphStoreResult<TensorManifestV1> {
    let bytes = read_verified(
        store,
        Hash::parse_prefixed(id)?,
        maximum,
        "tensor_manifest_missing",
    )?;
    TensorManifestV1::from_bytes(&bytes)
}

fn read_payload(
    store: &(impl TensorBlockPayloadStore + ?Sized),
    id: Hash,
    layout: &PayloadLayout,
) -> GraphStoreResult<Arc<[u8]>> {
    let bytes = read_verified(store, id, layout.bytes, "tensor_payload_missing")?;
    validate_payload(&bytes, layout)?;
    Ok(bytes)
}

fn read_verified(
    store: &(impl TensorBlockPayloadStore + ?Sized),
    id: Hash,
    maximum: usize,
    missing: &str,
) -> GraphStoreResult<Arc<[u8]>> {
    let bytes = store
        .get_tensor_block_bytes_bounded(&id.to_prefixed(), maximum)?
        .ok_or_else(|| failure(missing, format!("TensorBlock bytes are missing at {id}")))?;
    if bytes.len() > maximum {
        return Err(failure(
            "tensor_payload_read_limit",
            "payload store returned bytes beyond its requested bound",
        ));
    }
    if Hash::of(&bytes) != id {
        return Err(failure(
            "tensor_payload_address_mismatch",
            format!("TensorBlock bytes do not resolve to {id}"),
        ));
    }
    Ok(bytes)
}

fn validate_payload(bytes: &[u8], layout: &PayloadLayout) -> GraphStoreResult<()> {
    if bytes.len() != layout.bytes {
        return Err(failure(
            "tensor_payload_size_mismatch",
            format!(
                "tensor shape needs {} payload bytes, found {}",
                layout.bytes,
                bytes.len()
            ),
        ));
    }
    if cells_f32(bytes).any(|cell| !cell.is_finite()) {
        return Err(failure(
            "tensor_cell_non_finite",
            "tensor contains a non-finite f32 cell",
        ));
    }
    Ok(())
}

fn cells_f32(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .as_chunks::<CELL_BYTES>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
}

fn shape_overflow() -> GraphStoreError {
    failure(
        "tensor_shape_overflow",
        "tensor shape does not fit in addressable memory",
    )
}

fn manifest_encoding(error: impl ToString) -> GraphStoreError {
    failure("tensor_manifest_encoding", error.to_string())
}

fn failure(code: &str, message: impl Into<String>) -> GraphStoreError {
    GraphStoreError::new(code, message)
}
