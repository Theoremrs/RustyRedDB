use super::*;
use rustyred_thg_core::hash::Hash;
use rustyred_thg_core::tensor_derivation::{
    evaluate_tensor_dot_reference, NamedTensorAxes, TensorCellType, TensorDotResult,
    TensorDotScore, TensorEmbeddingSpace, TensorIndexedAxis, TensorManifestV1, TensorMappedAxis,
    TensorMetric, TensorNormalization, TensorReferenceLimits,
};
use rustyred_thg_core::{GraphStoreResult, RedCoreOptions, TensorBlockPayloadStore};
use std::sync::{Arc, Mutex};

const LIMITS: TensorReferenceLimits = TensorReferenceLimits {
    max_manifest_bytes: 4096,
    max_payload_bytes: 4096,
    max_cells: 1024,
    max_rows: 16,
};

fn manifest(payload: &[u8], labels: Option<&[&str]>) -> TensorManifestV1 {
    TensorManifestV1 {
        cell_type: TensorCellType::F32Le,
        axes: NamedTensorAxes {
            indexed: TensorIndexedAxis {
                name: "feature".into(),
                extent: 3,
            },
            mapped: labels.map(|labels| TensorMappedAxis {
                name: "chunk".into(),
                labels: labels.iter().map(|label| (*label).into()).collect(),
            }),
        },
        embedding_space: None,
        payload: Hash::of(payload),
        lineage: vec![TensorBlockManifestLineage {
            content_id: content_hash_bytes(b"named source"),
            kind: "fixture".into(),
            relation: "source".into(),
        }],
    }
}

fn encode_cells(cells: &[f32]) -> Vec<u8> {
    cells.iter().flat_map(|cell| cell.to_le_bytes()).collect()
}

fn embedding_space() -> TensorEmbeddingSpace {
    TensorEmbeddingSpace {
        model_assumption: "assumption:model".into(),
        preprocessing: Hash::of(b"prepared-fixture-v1"),
        normalization: TensorNormalization::None,
        metric: TensorMetric::DotProduct,
    }
}

fn fixture_input(
    payload_bytes: Vec<u8>,
    manifest: TensorManifestV1,
) -> TensorBlockPublicationInput {
    let manifest_bytes = manifest.to_bytes().unwrap();
    TensorBlockPublicationInput {
        pointer_id: "generation:named".into(),
        manifest_content_id: content_hash_bytes(&manifest_bytes),
        payload_content_id: content_hash_bytes(&payload_bytes),
        manifest_bytes,
        payload_bytes,
        manifest_lineage: manifest.lineage.clone(),
        lineage_inputs: vec![TensorBlockLineageInput {
            content_id: manifest.lineage[0].content_id.clone(),
            value_ref: "value:named-source".into(),
        }],
        assumptions: TensorBlockAssumptionRefs {
            graph_commit: "assumption:commit".into(),
            tensor_schema: "assumption:schema".into(),
            embedding_model: "assumption:model".into(),
            calibration_epoch: "assumption:calibration".into(),
        },
        operator_id: "operator:fixture".into(),
        environment_version: "fixture-v1".into(),
        annotation: Default::default(),
    }
}

#[test]
fn published_durable_named_rows_match_the_hand_calculated_dot_product() {
    let rows = encode_cells(&[1., 2., 3., -2., 0., 4., 0., -0., 0.]);
    let query = encode_cells(&[2., -1., 0.5]);
    let mut row_manifest = manifest(&rows, Some(&["east", "west", "zero"]));
    let mut query_manifest = manifest(&query, None);
    row_manifest.embedding_space = Some(embedding_space());
    query_manifest.embedding_space = Some(embedding_space());
    let row_input = fixture_input(rows, row_manifest);
    assert_eq!(
        row_input.manifest_content_id,
        "sha256:004e435140cfa755b1e7d070e0bbb788e153142116edea9ed006b086cccf8f2d",
    );
    let mut query_input = fixture_input(query, query_manifest);
    query_input.pointer_id = "generation:query".into();
    let path = tempfile::tempdir().unwrap();
    let mut graph = RedCoreGraphStore::open(path.path(), RedCoreOptions::default()).unwrap();
    graph
        .upsert_node(NodeRecord::new(
            "value:named-source",
            [VALUE_LABEL],
            serde_json::json!({"content_id": content_hash_bytes(b"named source")}),
        ))
        .unwrap();
    assert_eq!(row_input.assumptions, assumptions(&mut graph));
    let store = DiskObjectStore::from_chunk_store(graph.chunk_store_handle().unwrap()).unwrap();
    let published_rows = publish_tensor_block(&mut graph, &store, row_input).unwrap();
    let published_query = publish_tensor_block(&mut graph, &store, query_input).unwrap();
    drop(store);
    drop(graph);

    let graph = RedCoreGraphStore::open(path.path(), RedCoreOptions::default()).unwrap();
    let store = DiskObjectStore::from_chunk_store(graph.chunk_store_handle().unwrap()).unwrap();
    let result = evaluate_tensor_dot_reference(
        &store,
        &published_rows.manifest_content_id,
        &published_query.manifest_content_id,
        LIMITS,
    )
    .unwrap();
    assert_eq!(
        result,
        TensorDotResult {
            mapped_axis: Some("chunk".into()),
            scores: vec![score("east", 1.5), score("west", -2.), score("zero", 0.)],
        }
    );
    assert!(result.scores[2].score.is_sign_positive());
    assert_eq!(
        graph
            .neighbors(
                rustyred_thg_core::NeighborQuery::out(&published_rows.pointer_id)
                    .with_edge_type(TENSOR_BLOCK_POINTER_EDGE),
            )
            .unwrap()[0]
            .node_id,
        published_rows.value_id
    );
}

fn score(label: &str, score: f64) -> TensorDotScore {
    TensorDotScore {
        mapped_label: Some(label.into()),
        score,
    }
}

#[derive(Default)]
struct RecordingStore {
    data: InMemoryTensorBlockPayloadStore,
    reads: Mutex<Vec<(String, usize, usize)>>,
}

impl TensorBlockPayloadStore for RecordingStore {
    fn put_tensor_block_bytes(&self, id: &str, bytes: &[u8]) -> GraphStoreResult<()> {
        self.data.put_tensor_block_bytes(id, bytes)
    }

    fn get_tensor_block_bytes(&self, _: &str) -> GraphStoreResult<Option<Vec<u8>>> {
        panic!("reference evaluator attempted an unbounded fetch")
    }

    fn get_tensor_block_bytes_bounded(
        &self,
        id: &str,
        maximum: usize,
    ) -> GraphStoreResult<Option<Arc<[u8]>>> {
        let bytes = self.data.get_tensor_block_bytes_bounded(id, maximum)?;
        self.reads.lock().unwrap().push((
            id.to_owned(),
            maximum,
            bytes.as_ref().map_or(0, |bytes| bytes.len()),
        ));
        Ok(bytes)
    }
}

impl RecordingStore {
    fn put(&self, bytes: &[u8]) -> String {
        let id = content_hash_bytes(bytes);
        self.put_tensor_block_bytes(&id, bytes).unwrap();
        id
    }

    fn put_manifest(&self, value: &TensorManifestV1) -> String {
        self.put(&value.to_bytes().unwrap())
    }

    fn reads(&self) -> Vec<(String, usize, usize)> {
        std::mem::take(&mut *self.reads.lock().unwrap())
    }
}

#[test]
fn shape_space_and_budget_refusals_precede_any_payload_fetch() {
    let fixture = encode_cells(&[1., 2., 3.]);
    let store = RecordingStore::default();
    let mut left = manifest(&fixture, Some(&["first"]));
    left.embedding_space = Some(embedding_space());
    let left_id = store.put_manifest(&left);
    let mut query = manifest(&fixture, None);
    query.embedding_space = Some(embedding_space());
    let query_id = store.put_manifest(&query);
    let expect = |right_id: &str, limits, expected: &str| {
        let error = evaluate_tensor_dot_reference(&store, &left_id, right_id, limits).unwrap_err();
        assert_eq!(error.code, expected, "{error}");
        let observed = store.reads();
        assert_eq!(observed.len(), 2, "only manifests were fetched");
        assert_eq!(observed[0].0, left_id);
        assert_eq!(observed[1].0, right_id);
    };
    let mut wrong_axis = query.clone();
    wrong_axis.axes.indexed.name = "other_feature".into();
    expect(
        &store.put_manifest(&wrong_axis),
        LIMITS,
        "tensor_axis_mismatch",
    );
    wrong_axis.axes.indexed.name = "feature".into();
    wrong_axis.axes.indexed.extent = 4;
    expect(
        &store.put_manifest(&wrong_axis),
        LIMITS,
        "tensor_axis_mismatch",
    );
    let mut wrong_space = query.clone();
    wrong_space.embedding_space.as_mut().unwrap().preprocessing = Hash::of(b"other");
    expect(
        &store.put_manifest(&wrong_space),
        LIMITS,
        "tensor_space_mismatch",
    );
    let space = embedding_space();
    for incompatible in [
        TensorEmbeddingSpace {
            model_assumption: "assumption:model-v2".into(),
            ..space.clone()
        },
        TensorEmbeddingSpace {
            normalization: TensorNormalization::L2Unit,
            ..space.clone()
        },
        TensorEmbeddingSpace {
            metric: TensorMetric::Cosine,
            ..space
        },
    ] {
        wrong_space.embedding_space = Some(incompatible);
        expect(
            &store.put_manifest(&wrong_space),
            LIMITS,
            "tensor_space_mismatch",
        );
    }
    wrong_space.embedding_space = None;
    expect(
        &store.put_manifest(&wrong_space),
        LIMITS,
        "tensor_space_mismatch",
    );
    for limits in [
        TensorReferenceLimits {
            max_payload_bytes: 23,
            ..LIMITS
        },
        TensorReferenceLimits {
            max_cells: 5,
            ..LIMITS
        },
        TensorReferenceLimits {
            max_rows: 0,
            ..LIMITS
        },
    ] {
        expect(&query_id, limits, "tensor_reference_limit");
    }
    let mut enormous_left = left;
    enormous_left.axes.indexed.extent = u64::MAX;
    let enormous_left = store.put_manifest(&enormous_left);
    let mut enormous_query = query;
    enormous_query.axes.indexed.extent = u64::MAX;
    let enormous_query = store.put_manifest(&enormous_query);
    let error =
        evaluate_tensor_dot_reference(&store, &enormous_left, &enormous_query, LIMITS).unwrap_err();
    assert_eq!(error.code, "tensor_shape_overflow");
    assert_eq!(store.reads().len(), 2);
}

#[test]
fn absent_support_zero_cells_and_missing_or_invalid_payloads_are_distinct() {
    let store = RecordingStore::default();
    let query = encode_cells(&[1., 1., 1.]);
    store.put(&query);
    let query_id = store.put_manifest(&manifest(&query, None));
    assert_eq!(
        evaluate_tensor_dot_reference(
            &store,
            &content_hash_bytes(b"missing manifest"),
            &query_id,
            LIMITS
        )
        .unwrap_err()
        .code,
        "tensor_manifest_missing",
    );
    let opaque = store.put(b"opaque manifest from an earlier release");
    assert_eq!(
        evaluate_tensor_dot_reference(&store, &opaque, &query_id, LIMITS)
            .unwrap_err()
            .code,
        "tensor_manifest_unsupported",
    );
    assert_eq!(
        evaluate_tensor_dot_reference(
            &store,
            &query_id,
            &query_id,
            TensorReferenceLimits {
                max_manifest_bytes: 1,
                ..LIMITS
            }
        )
        .unwrap_err()
        .code,
        "tensor_payload_read_limit",
    );
    let empty = store.put_manifest(&manifest(&[], Some(&[])));
    assert_eq!(
        evaluate_tensor_dot_reference(&store, &empty, &query_id, LIMITS)
            .unwrap_err()
            .code,
        "tensor_payload_missing",
    );
    store.put(&[]);
    assert_eq!(
        evaluate_tensor_dot_reference(&store, &empty, &query_id, LIMITS).unwrap(),
        TensorDotResult {
            mapped_axis: Some("chunk".into()),
            scores: vec![]
        },
    );
    let short = encode_cells(&[0., 0.]);
    store.put(&short);
    let short = store.put_manifest(&manifest(&short, Some(&["row"])));
    assert_eq!(
        evaluate_tensor_dot_reference(&store, &short, &query_id, LIMITS)
            .unwrap_err()
            .code,
        "tensor_payload_size_mismatch"
    );
    for cell in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let invalid = encode_cells(&[0., cell, 0.]);
        store.put(&invalid);
        let invalid = store.put_manifest(&manifest(&invalid, Some(&["row"])));
        assert_eq!(
            evaluate_tensor_dot_reference(&store, &invalid, &query_id, LIMITS)
                .unwrap_err()
                .code,
            "tensor_cell_non_finite"
        );
    }
    let order_sensitive = encode_cells(&[f32::MAX, 1., -f32::MAX]);
    store.put(&order_sensitive);
    let order_sensitive = store.put_manifest(&manifest(&order_sensitive, None));
    assert_eq!(
        evaluate_tensor_dot_reference(&store, &order_sensitive, &query_id, LIMITS).unwrap(),
        TensorDotResult {
            mapped_axis: None,
            scores: vec![TensorDotScore {
                mapped_label: None,
                score: 0.
            }]
        }
    );
    let wide_cells = encode_cells(&[f32::MAX, 0., 0.]);
    store.put(&wide_cells);
    let wide = store.put_manifest(&manifest(&wide_cells, None));
    let wide_result = evaluate_tensor_dot_reference(&store, &wide, &wide, LIMITS).unwrap();
    assert_eq!(wide_result.scores[0].score, f64::from(f32::MAX).powi(2));
}

#[test]
fn publication_checks_the_named_manifest_before_storing_bytes() {
    let payload = encode_cells(&[1., 2., 3.]);
    let base = manifest(&payload, None);
    let fixture = fixture_input(payload.clone(), base.clone());
    let mut bad_payload = fixture.clone();
    bad_payload.payload_bytes = encode_cells(&[1., 2., 4.]);
    bad_payload.payload_content_id = content_hash_bytes(&bad_payload.payload_bytes);
    let mut bad_lineage = fixture.clone();
    bad_lineage.manifest_lineage[0].kind = "substituted".into();
    let mut space = base;
    let mut wrong_model = embedding_space();
    wrong_model.model_assumption = "assumption:wrong-model".into();
    space.embedding_space = Some(wrong_model);
    let bad_space = fixture_input(payload.clone(), space);
    let mut graph = InMemoryGraphStore::new();
    let store = InMemoryTensorBlockPayloadStore::new();
    for (input, expected) in [
        (bad_payload, "tensor_manifest_payload_mismatch"),
        (bad_lineage, "tensor_manifest_lineage_mismatch"),
        (bad_space, "tensor_space_assumption_mismatch"),
    ] {
        assert_eq!(
            publish_tensor_block(&mut graph, &store, input)
                .unwrap_err()
                .code,
            expected
        );
        assert_eq!(store.stored_bytes().unwrap(), 0);
        assert!(graph.get_node("generation:named").is_none());
    }
    for labels in [&["second", "first"][..], &["same", "same"][..]] {
        let invalid = manifest(&payload, Some(labels));
        assert_eq!(invalid.to_bytes().unwrap_err().code, "tensor_shape_invalid");
    }
}

#[test]
fn original_reads_for_a_fixed_hotset_do_not_grow_with_the_corpus() {
    let store = RecordingStore::default();
    let query = encode_cells(&[1., 2., 3.]);
    let query_payload = store.put(&query);
    let query_id = store.put_manifest(&manifest(&query, None));
    let hotset = [1., 2., 3.].map(|value| {
        let payload = encode_cells(&[value; 3]);
        let payload_id = store.put(&payload);
        let manifest_id = store.put_manifest(&manifest(&payload, Some(&["hot"])));
        (manifest_id, payload_id, f64::from(value) * 6.)
    });
    let probe = || {
        let mut payload_bytes = 0;
        for (id, payload_id, expected) in &hotset {
            let output = evaluate_tensor_dot_reference(&store, id, &query_id, LIMITS).unwrap();
            assert_eq!(output.scores, vec![score("hot", *expected)]);
            let reads = store.reads();
            assert_eq!(reads.len(), 4);
            assert_eq!(reads[0].0, *id);
            assert_eq!(reads[1].0, query_id);
            assert_eq!(reads[2], (payload_id.clone(), 12, 12));
            assert_eq!(reads[3], (query_payload.clone(), 12, 12));
            payload_bytes += reads[2].2 + reads[3].2;
        }
        payload_bytes
    };
    let first = probe();
    for value in 4..1028 {
        let cold = encode_cells(&[value as f32, 0., 0.]);
        store.put(&cold);
        store.put_manifest(&manifest(&cold, Some(&["cold"])));
    }
    let grown = probe();
    assert_eq!((first, grown), (72, 72));
    println!("fixed hotset of three scores fetched {first} original payload bytes before and {grown} after adding 1024 unrelated tensors");
}
