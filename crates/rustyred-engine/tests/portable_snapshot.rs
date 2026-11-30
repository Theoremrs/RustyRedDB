use rustyred_thg_core::rr_file::{PortableSnapshotLimits, RustyRed, RR_HEADER_LEN};
use rustyred_thg_core::{NodeRecord, RedCoreDurability, RedCoreGraphStore, RedCoreOptions};
use serde_json::json;
use std::sync::{Arc, Mutex};
use theorem_oplog::{LogFile, PhysicalLogError};
use theorem_surface_contracts::desktop::DeviceId;

#[derive(Debug, Clone)]
struct ObservedLog(Arc<Mutex<ObservedBytes>>);

#[derive(Debug)]
struct ObservedBytes {
    bytes: Vec<u8>,
    read_bytes: usize,
}

impl ObservedLog {
    fn new(bytes: Vec<u8>) -> Self {
        Self(Arc::new(Mutex::new(ObservedBytes {
            bytes,
            read_bytes: 0,
        })))
    }
}

impl LogFile for ObservedLog {
    fn len(&self) -> Result<u64, PhysicalLogError> {
        Ok(self.0.lock().unwrap().bytes.len() as u64)
    }

    fn read_exact_at(&mut self, offset: u64, buffer: &mut [u8]) -> Result<(), PhysicalLogError> {
        let mut source = self.0.lock().unwrap();
        let start = usize::try_from(offset).unwrap();
        let bytes = source
            .bytes
            .get(start..start + buffer.len())
            .expect("read stayed inside retained source");
        buffer.copy_from_slice(bytes);
        source.read_bytes += buffer.len();
        Ok(())
    }

    fn append(&mut self, _: &[u8]) -> Result<(), PhysicalLogError> {
        panic!("reader attempted to append")
    }

    fn truncate(&mut self, _: u64) -> Result<(), PhysicalLogError> {
        panic!("reader attempted to truncate")
    }

    fn sync(&mut self) -> Result<(), PhysicalLogError> {
        panic!("reader attempted to sync")
    }

    fn sync_directory(&mut self) -> Result<(), PhysicalLogError> {
        panic!("reader attempted to sync its directory")
    }
}

fn fixture(path: &std::path::Path) -> Vec<u8> {
    let database = RustyRed::create(path, &DeviceId::new("portable-fixture")).unwrap();
    let mut graph = RedCoreGraphStore::open_native_file(
        &database,
        RedCoreOptions {
            durability: RedCoreDurability::AofAlways,
            ..RedCoreOptions::default()
        },
    )
    .unwrap();
    graph.set_control_events(false);
    graph
        .upsert_node(NodeRecord::new(
            "note",
            ["Note"],
            json!({"title": "Retained"}),
        ))
        .unwrap();
    drop(graph);
    drop(database);
    std::fs::read(path).unwrap()
}

fn limits() -> PortableSnapshotLimits {
    PortableSnapshotLimits {
        source_bytes: 1 << 20,
        frames: 256,
        mount_decode_bytes: 1 << 20,
        state_bytes: 64 * 1024,
        point_bytes: 64 * 1024,
    }
}

#[test]
fn retained_portable_snapshot_matches_canonical_reads_and_enforces_limits() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("snapshot.RR");
    let bytes = fixture(&path);
    let source = ObservedLog::new(bytes.clone());
    let snapshot =
        RustyRed::open_portable_graph_snapshot(Box::new(source.clone()), limits()).unwrap();
    let native = RustyRed::open_read_only(&path).unwrap();
    assert_eq!(&snapshot.database, native.database());
    assert_eq!(snapshot.committed, native.committed_root().unwrap());
    let head = snapshot.graph.unwrap();
    assert_eq!(head.transaction(), 1);
    let record = head.get_node("note").unwrap().unwrap();
    assert_eq!(record.properties, json!({"title": "Retained"}));
    #[cfg(unix)]
    {
        let (id, native_head) = RustyRed::open_graph_snapshot(&path, 64 * 1024, 64 * 1024).unwrap();
        assert_eq!(id, snapshot.database);
        let native_head = native_head.unwrap();
        assert_eq!(head.logical_root(), native_head.logical_root());
        assert_eq!(head.payload_root(), native_head.payload_root());
        assert_eq!(Some(record), native_head.get_node("note").unwrap());
    }
    assert_eq!(
        head.get_node_with_byte_limit("note", 0).unwrap_err().code,
        "chunk_read_bound_refused"
    );
    assert_eq!(source.0.lock().unwrap().bytes, bytes);
    assert_eq!(std::fs::read(&path).unwrap(), bytes);

    // An adapter that violates the retention contract by changing length is
    // refused on a fresh point read.
    source.0.lock().unwrap().bytes.push(0);
    assert_eq!(
        head.get_node("note").unwrap_err().code,
        "rr_snapshot_source_changed"
    );
}

#[test]
fn portable_admission_bounds_source_frames_and_damaged_extent_before_payload_reads() {
    let directory = tempfile::tempdir().unwrap();
    let bytes = fixture(&directory.path().join("snapshot.RR"));
    let too_large = ObservedLog::new(bytes.clone());
    let error = RustyRed::open_portable_graph_snapshot(
        Box::new(too_large.clone()),
        PortableSnapshotLimits {
            source_bytes: bytes.len() as u64 - 1,
            ..limits()
        },
    )
    .err()
    .expect("physical bound must refuse");
    assert_eq!(error.code, "rr_snapshot_source_limit");
    assert_eq!(too_large.0.lock().unwrap().read_bytes, 0);

    let no_frames = ObservedLog::new(bytes.clone());
    let error = RustyRed::open_portable_graph_snapshot(
        Box::new(no_frames.clone()),
        PortableSnapshotLimits {
            frames: 0,
            ..limits()
        },
    )
    .err()
    .expect("frame bound must refuse");
    assert_eq!(error.code, "chunk_store_snapshot_frame_limit");
    assert_eq!(
        no_frames.0.lock().unwrap().read_bytes,
        RR_HEADER_LEN as usize
    );

    // Declare a raw 64 MiB frame at the end of an identity block. The parser
    // can read the 47-byte fixed header, then must refuse before the payload.
    let mut torn = bytes[..RR_HEADER_LEN as usize].to_vec();
    torn.extend_from_slice(b"RRCJ\x01\x01");
    torn.extend_from_slice(&[0; 32]);
    torn.extend_from_slice(&(64_u32 * 1024 * 1024).to_le_bytes());
    torn.push(0);
    torn.extend_from_slice(&(64_u32 * 1024 * 1024).to_le_bytes());
    let damaged = ObservedLog::new(torn.clone());
    let error = RustyRed::open_portable_graph_snapshot(Box::new(damaged.clone()), limits())
        .err()
        .expect("physical extent must refuse");
    assert_eq!(error.code, "chunk_store_inventory_torn_tail");
    assert_eq!(damaged.0.lock().unwrap().read_bytes, torn.len());
}

#[test]
fn empty_snapshot_retains_the_selected_source_until_drop() {
    let directory = tempfile::tempdir().unwrap();
    let bytes = fixture(&directory.path().join("snapshot.RR"));
    let source = ObservedLog::new(bytes[..RR_HEADER_LEN as usize].to_vec());
    let snapshot =
        RustyRed::open_portable_graph_snapshot(Box::new(source.clone()), limits()).unwrap();
    assert!(snapshot.committed.is_none());
    assert!(snapshot.graph.is_none());
    assert_eq!(Arc::strong_count(&source.0), 2);
    drop(snapshot);
    assert_eq!(Arc::strong_count(&source.0), 1);
}

#[test]
fn mount_counts_compressed_cold_frames_and_verification_rereads() {
    use rustyred_thg_core::chunk_store::ChunkStore;
    use rustyred_thg_core::hash::Hash;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("snapshot.RR");
    let initial = fixture(&path);
    let device = DeviceId::new("portable-fixture");
    let first = vec![b'A'; 128 * 1024];
    let second = vec![b'B'; first.len()];
    let append = |bytes: &[u8]| {
        let file = RustyRed::open(&path, &device).unwrap();
        file.store().write(&[(Hash::of(bytes), bytes)]).unwrap();
        drop(file);
        std::fs::read(&path).unwrap()
    };
    let with_first = append(&first);
    let bytes = append(&second);
    let first_frame = &with_first[initial.len()..];
    let second_frame = &bytes[with_first.len()..];
    assert_eq!(
        first_frame[42], 1,
        "the native writer compressed the first cold frame"
    );
    assert_eq!(
        second_frame[42], 1,
        "the native writer compressed the second cold frame"
    );
    assert!(
        bytes.len() < first.len(),
        "the physical source is much smaller than its decoded work"
    );

    let baseline =
        RustyRed::open_portable_graph_snapshot(Box::new(ObservedLog::new(bytes.clone())), limits())
            .unwrap();
    let mut scan_decoded = 0;
    let mut offset = RR_HEADER_LEN as usize;
    while offset < bytes.len() {
        scan_decoded +=
            u32::from_le_bytes(bytes[offset + 38..offset + 42].try_into().unwrap()) as usize;
        let encoded =
            u32::from_le_bytes(bytes[offset + 43..offset + 47].try_into().unwrap()) as usize;
        offset += 51 + encoded;
    }
    assert!(
        baseline.mount_decoded_bytes > scan_decoded,
        "catalog and state verification are charged too"
    );

    let mut repeated = bytes;
    repeated.extend_from_slice(first_frame);
    let expected = baseline.mount_decoded_bytes + 2 * first.len();
    let at_limit = RustyRed::open_portable_graph_snapshot(
        Box::new(ObservedLog::new(repeated.clone())),
        PortableSnapshotLimits {
            mount_decode_bytes: expected,
            ..limits()
        },
    )
    .unwrap();
    assert_eq!(
        at_limit.mount_decoded_bytes, expected,
        "a duplicate also re-reads the earlier frame"
    );
    assert_eq!(at_limit.committed, baseline.committed);
    assert_eq!(
        at_limit.graph.unwrap().get_node("note").unwrap(),
        baseline.graph.unwrap().get_node("note").unwrap()
    );

    for budget in [first.len() - 1, expected - 1] {
        let error = RustyRed::open_portable_graph_snapshot(
            Box::new(ObservedLog::new(repeated.clone())),
            PortableSnapshotLimits {
                mount_decode_bytes: budget,
                ..limits()
            },
        )
        .err()
        .expect("a compressed or repeated frame must consume the mount budget");
        assert_eq!(error.code, "rr_snapshot_mount_decode_limit");
    }
    #[cfg(unix)]
    assert!(RustyRed::open_graph_snapshot(&path, 64 * 1024, 64 * 1024)
        .unwrap()
        .1
        .unwrap()
        .get_node("note")
        .unwrap()
        .is_some());
}
