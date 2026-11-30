use rustyred::{Database, NodeRecord, PropertyRead};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct Fixture {
    properties: Value,
    lookups: Vec<Lookup>,
}

#[derive(Deserialize)]
struct Lookup {
    node: String,
    property: String,
    expected: Value,
}

#[test]
fn compatibility_property_golden_round_trips_from_the_native_file() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("fixtures/property-json-v1.json")).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("fixture.rr");
    let mut db = Database::create(&path).unwrap();
    db.upsert_node(NodeRecord::new("fixture", ["Item"], fixture.properties))
        .unwrap();
    drop(db);

    let bytes = std::fs::read(&path).unwrap();
    let db = Database::open(&path).unwrap();
    let pinned = db.value().unwrap();
    for lookup in fixture.lookups {
        let current = db
            .get_node_property(&lookup.node, &lookup.property)
            .unwrap();
        let retained = pinned
            .get_node_property(&lookup.node, &lookup.property)
            .unwrap();
        assert_eq!(retained, current);
        assert_eq!(serde_json::to_value(retained).unwrap(), lookup.expected);
    }
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}

#[test]
fn non_object_properties_are_an_error_even_if_the_field_does_not_exist() {
    let mut db = Database::in_memory();
    for properties in [json!(null), json!(["field"]), json!(17)] {
        db.upsert_node(NodeRecord::new("fixture", ["Item"], properties))
            .unwrap();
        assert_eq!(
            db.get_node_property("fixture", "arbitrary")
                .unwrap_err()
                .code,
            "property_container_not_object"
        );
    }
}

#[test]
fn wide_integers_and_signed_zero_use_the_stored_json_codec() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("numbers.rr");
    let mut db = Database::create(&path).unwrap();
    db.upsert_node(NodeRecord::new(
        "fixture",
        ["Item"],
        json!({"low": i64::MIN, "high": u64::MAX, "negativeZero": -0.0}),
    ))
    .unwrap();
    drop(db);
    let db = Database::open_read_only(path).unwrap();
    for (property, bytes) in [
        ("low", "-9223372036854775808"),
        ("high", "18446744073709551615"),
        ("negativeZero", "-0.0"),
    ] {
        let PropertyRead::Value {
            codec,
            canonical_json,
            ..
        } = db.get_node_property("fixture", property).unwrap()
        else {
            panic!("present property");
        };
        assert_eq!(codec, "rustyred.graph-json.v1");
        assert_eq!(canonical_json, bytes);
    }
}
