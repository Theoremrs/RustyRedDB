use rustyred::{Database, NodeRecord};
use serde_json::json;

fn main() {
    let path = std::env::args_os().nth(1).expect("fixture output path");
    let mut database = Database::create(path).expect("create disposable canonical .RR");
    database
        .upsert_node(NodeRecord::new(
            "canonical-node",
            ["Note"],
            json!({"title": "Retained canonical record"}),
        ))
        .expect("commit the canonical fixture");
    for (id, content) in [("cold-a", "A"), ("cold-b", "B")] {
        database
            .upsert_node(NodeRecord::new(
                id,
                ["Cold"],
                json!({"content": content.repeat(12 * 1024)}),
            ))
            .expect("commit compressed cold data");
    }
}
