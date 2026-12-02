use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use rustyred_thg_core::{
    GraphRead, GraphStoreError, InMemoryGraphStore, NeighborHit, NeighborQuery, NodeQuery,
    NodeRecord,
};
use serde_json::{json, Map, Value};

use crate::cypher::ast::{
    AggOp, CmpOp, CypherPattern, EdgeChain, EdgeDirection, EdgePattern, EdgeVarLength, NodePattern,
    ParsedCypher, PropertyFilter, ReturnItem, WhereExpr, WithClause, WithItem,
};
use crate::cypher::planner::{
    self, AggregateOutput, AggregateSpec, PlanSteeringState, PlannerSteeringDecision,
    PlannerSteeringPolicy,
};
use crate::error::CypherError;
use crate::read_gate::{neighbor_direction, node_matches_pattern};

pub trait CypherGraph {
    fn get_node(&self, id: &str) -> Result<Option<NodeRecord>, GraphStoreError>;
    fn query_nodes(&self, query: NodeQuery) -> Result<Vec<NodeRecord>, GraphStoreError>;

    /// Lend the same matching records and order as `query_nodes`. Adapters
    /// that cannot lend records keep using their existing owned query.
    fn matching_node_refs(
        &self,
        _query: &NodeQuery,
    ) -> Option<Box<dyn Iterator<Item = &NodeRecord> + '_>> {
        None
    }

    fn neighbors(&self, query: NeighborQuery) -> Result<Vec<NeighborHit>, GraphStoreError>;
    fn graph_version(&self) -> Result<u64, GraphStoreError>;
}

#[derive(Clone, Debug)]
pub struct ReadOutcome {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
    pub named_rows: Vec<Map<String, Value>>,
    pub truncated: bool,
    pub total_available: usize,
    pub shape_key: String,
    pub decision: Option<PlannerSteeringDecision>,
    pub selected_candidate_id: String,
    pub native_candidate_id: String,
    pub cost_units: f64,
    pub seed_count: usize,
    pub edges_touched: usize,
    pub plan_operation: String,
}

#[derive(Clone, Debug)]
pub struct PlanPreview {
    pub shape_key: String,
    pub selected_candidate_id: String,
    pub native_candidate_id: String,
    pub decision: Option<PlannerSteeringDecision>,
}

pub fn explain_read(parsed: &ParsedCypher, steering: Option<&PlanSteeringState>) -> PlanPreview {
    match &parsed.pattern {
        CypherPattern::Node(node) => PlanPreview {
            shape_key: format!("node|{}", node.label.as_deref().unwrap_or("*")),
            selected_candidate_id: "node_scan".into(),
            native_candidate_id: "node_scan".into(),
            decision: Some(PlannerSteeringDecision {
                selected_candidate_id: "node_scan".into(),
                native_candidate_id: "node_scan".into(),
                abstained: true,
                reason: "single_candidate".into(),
                score: 0.0,
                observed_candidate_count: 0,
            }),
        },
        CypherPattern::Edge(edge) => {
            let left_filter = parsed
                .eq_filter()
                .filter(|filter| filter.binding == edge.left.binding);
            let right_filter = parsed
                .eq_filter()
                .filter(|filter| filter.binding == edge.right.binding);
            let right_anchorable = edge.right.label.is_some() || !edge.right.properties.is_empty();
            let candidates = planner::enumerate_edge_pattern_candidates(right_anchorable);
            let shape_key = planner::edge_pattern_shape_key(
                edge.left.label.as_deref(),
                &property_keys(&edge.left, left_filter.as_ref()),
                &edge.edge_type,
                edge.right.label.as_deref(),
                &property_keys(&edge.right, right_filter.as_ref()),
            );
            let decision = steering.and_then(|state| {
                planner::steer_plan_candidates(
                    &candidates,
                    &state.metrics_for(&shape_key),
                    PlannerSteeringPolicy {
                        trial_nonce: Some(state.next_trial_nonce()),
                        ..PlannerSteeringPolicy::default()
                    },
                )
            });
            let native = candidates
                .iter()
                .min_by_key(|candidate| candidate.native_rank)
                .map(|candidate| candidate.candidate_id.clone())
                .unwrap_or_else(|| planner::PLAN_CANDIDATE_EXPAND_LEFT_OUT.to_string());
            let selected = decision
                .as_ref()
                .map(|item| item.selected_candidate_id.clone())
                .unwrap_or_else(|| native.clone());
            PlanPreview {
                shape_key,
                selected_candidate_id: selected,
                native_candidate_id: native,
                decision,
            }
        }
        CypherPattern::EdgeChain(chain) => PlanPreview {
            shape_key: format!(
                "chain|{}",
                chain
                    .steps
                    .iter()
                    .map(|step| step.edge_type.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            selected_candidate_id: "chain_expand".into(),
            native_candidate_id: "chain_expand".into(),
            decision: Some(PlannerSteeringDecision {
                selected_candidate_id: "chain_expand".into(),
                native_candidate_id: "chain_expand".into(),
                abstained: true,
                reason: "single_candidate".into(),
                score: 0.0,
                observed_candidate_count: 0,
            }),
        },
        CypherPattern::EdgeVarLength(var) => PlanPreview {
            shape_key: format!("var|{}", var.edge_type),
            selected_candidate_id: "var_expand".into(),
            native_candidate_id: "var_expand".into(),
            decision: Some(PlannerSteeringDecision {
                selected_candidate_id: "var_expand".into(),
                native_candidate_id: "var_expand".into(),
                abstained: true,
                reason: "single_candidate".into(),
                score: 0.0,
                observed_candidate_count: 0,
            }),
        },
    }
}

#[derive(Clone)]
struct Binding<'a> {
    nodes: BTreeMap<String, Cow<'a, NodeRecord>>,
    path_nodes: BTreeMap<String, Vec<String>>,
    path_rels: BTreeMap<String, Vec<String>>,
}

impl Binding<'_> {
    fn new() -> Self {
        Self {
            nodes: BTreeMap::new(),
            path_nodes: BTreeMap::new(),
            path_rels: BTreeMap::new(),
        }
    }
}

pub fn execute_read<G: CypherGraph>(
    store: &G,
    parsed: &ParsedCypher,
    steering: Option<&PlanSteeringState>,
    row_cap: usize,
) -> Result<ReadOutcome, CypherError> {
    let cap = row_cap.max(1);
    let needs_full_set = needs_wide_scan(parsed);
    let budget = match_budget(parsed, cap);
    let (bindings, meta) = match &parsed.pattern {
        CypherPattern::Node(node) => execute_node(store, parsed, node, budget)?,
        CypherPattern::Edge(edge) => execute_edge(store, parsed, edge, steering, budget)?,
        CypherPattern::EdgeChain(chain) => execute_chain(store, parsed, chain, budget)?,
        CypherPattern::EdgeVarLength(var) => execute_var_length(store, parsed, var, budget)?,
    };
    let scan_truncated = meta.coverage != ScanCoverage::Complete;
    if let ScanCoverage::Incomplete(reason) = meta.coverage {
        if needs_full_set {
            let limit = budget.saturating_sub(1);
            let message = match reason {
                IncompleteReason::MatchBudgetExceeded => {
                    format!("query requires more than {limit} matched rows for an exact result")
                }
                IncompleteReason::CandidateBudgetExceeded => format!(
                    "query requires scanning more than {limit} candidate nodes for an exact result"
                ),
            };
            return Err(CypherError::invalid("exactness_budget_exceeded", message));
        }
    }
    let mut named = shape_bindings(parsed, &bindings)?;
    if parsed.distinct {
        let mut seen = BTreeSet::new();
        named.retain(|row| seen.insert(serde_json::to_string(row).unwrap_or_default()));
    }
    planner::sort_rows(&mut named, &parsed.order_by);
    if let Some(skip) = parsed.skip {
        named = planner::skip_rows(named, skip);
    }
    if parsed.limit_specified {
        named.truncate(parsed.limit);
    }
    let total_available = named.len();
    let truncated = named.len() > cap || scan_truncated;
    if named.len() > cap {
        named.truncate(cap);
    }
    let columns: Vec<String> = parsed
        .returns
        .iter()
        .map(|item| item.key().to_string())
        .collect();
    let rows = named
        .iter()
        .map(|row| {
            columns
                .iter()
                .map(|col| row.get(col).cloned().unwrap_or(Value::Null))
                .collect()
        })
        .collect();
    Ok(ReadOutcome {
        columns,
        rows,
        named_rows: named,
        truncated,
        total_available,
        shape_key: meta.shape_key,
        decision: meta.decision,
        selected_candidate_id: meta.selected,
        native_candidate_id: meta.native,
        cost_units: meta.cost,
        seed_count: meta.seed_count,
        edges_touched: meta.edges_touched,
        plan_operation: meta.plan_operation,
    })
}

fn needs_wide_scan(parsed: &ParsedCypher) -> bool {
    parsed.distinct
        || parsed.skip.is_some()
        || !parsed.order_by.is_empty()
        || parsed.with_clause.is_some()
        || returns_have_aggregate(&parsed.returns)
        || has_residual_where(parsed)
}

fn has_residual_where(parsed: &ParsedCypher) -> bool {
    if parsed.where_expr.is_none() {
        return false;
    }
    let Some(filter) = parsed.eq_filter() else {
        return true;
    };
    let anchor = match &parsed.pattern {
        CypherPattern::Node(node) => node,
        CypherPattern::Edge(edge) => &edge.left,
        CypherPattern::EdgeChain(chain) => &chain.start,
        CypherPattern::EdgeVarLength(var) => &var.from,
    };
    !eq_filter_pushed_to(anchor, &filter)
}

fn eq_filter_pushed_to(node: &NodePattern, filter: &PropertyFilter) -> bool {
    filter.binding == node.binding
        && node
            .properties
            .get(&filter.key)
            .is_none_or(|value| value == &filter.value)
}

fn match_budget(parsed: &ParsedCypher, cap: usize) -> usize {
    if needs_wide_scan(parsed) {
        10_000usize.max(cap).saturating_add(1)
    } else {
        let ast_need = parsed
            .skip
            .unwrap_or(0)
            .saturating_add(if parsed.limit_specified {
                parsed.limit
            } else {
                cap
            });
        ast_need.max(cap).saturating_add(1)
    }
}

fn returns_have_aggregate(items: &[ReturnItem]) -> bool {
    items.iter().any(is_aggregate_item)
}

fn is_aggregate_item(item: &ReturnItem) -> bool {
    match item {
        ReturnItem::Count { .. } | ReturnItem::Aggregate { .. } => true,
        ReturnItem::Aliased { item, .. } => is_aggregate_item(item),
        _ => false,
    }
}

fn shape_bindings(
    parsed: &ParsedCypher,
    bindings: &[Binding<'_>],
) -> Result<Vec<Map<String, Value>>, CypherError> {
    if let Some(with) = &parsed.with_clause {
        let rows = apply_with(with, bindings);
        return Ok(project_return_from_rows(parsed, rows));
    }
    if returns_have_aggregate(&parsed.returns) {
        return Ok(apply_return_aggregate(parsed, bindings));
    }
    bindings
        .iter()
        .map(|binding| project_binding(parsed, binding))
        .collect()
}

fn apply_with(with: &WithClause, bindings: &[Binding<'_>]) -> Vec<Map<String, Value>> {
    let group_keys: Vec<String> = with
        .items
        .iter()
        .filter_map(|item| match item {
            WithItem::Field { alias, .. } => Some(alias.clone()),
            WithItem::Aggregate { .. } => None,
        })
        .collect();
    let aggs: Vec<AggregateOutput> = with
        .items
        .iter()
        .filter_map(|item| match item {
            WithItem::Aggregate {
                op,
                alias,
                binding,
                key,
            } => Some(AggregateOutput {
                alias: alias.clone(),
                op: *op,
                source_key: agg_source_key(binding, key),
            }),
            WithItem::Field { .. } => None,
        })
        .collect();
    let mut source_rows = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let mut row = Map::new();
        for item in &with.items {
            match item {
                WithItem::Field {
                    binding: name,
                    key,
                    alias,
                } => {
                    row.insert(alias.clone(), field_value(binding, name, key.as_deref()));
                }
                WithItem::Aggregate {
                    binding: name, key, ..
                } => {
                    if let Some(source_key) = agg_source_key(name, key) {
                        row.insert(
                            source_key.clone(),
                            field_value(binding, name.as_deref().unwrap_or(""), key.as_deref()),
                        );
                    }
                }
            }
        }
        source_rows.push(row);
    }
    if aggs.is_empty() {
        source_rows
    } else {
        planner::aggregate(&source_rows, &AggregateSpec { group_keys, aggs })
    }
}

fn apply_return_aggregate(
    parsed: &ParsedCypher,
    bindings: &[Binding<'_>],
) -> Vec<Map<String, Value>> {
    let mut group_keys = Vec::new();
    let mut aggs = Vec::new();
    for item in &parsed.returns {
        collect_return_agg_spec(item, &mut group_keys, &mut aggs);
    }
    let mut source_rows = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let mut row = Map::new();
        for item in &parsed.returns {
            fill_return_source(item, binding, &mut row);
        }
        source_rows.push(row);
    }
    planner::aggregate(&source_rows, &AggregateSpec { group_keys, aggs })
}

fn collect_return_agg_spec(
    item: &ReturnItem,
    group_keys: &mut Vec<String>,
    aggs: &mut Vec<AggregateOutput>,
) {
    match item {
        ReturnItem::Aliased { item, alias } => match item.as_ref() {
            ReturnItem::Count { .. } => aggs.push(AggregateOutput {
                alias: alias.clone(),
                op: AggOp::Count,
                source_key: None,
            }),
            ReturnItem::Aggregate {
                op, binding, key, ..
            } => aggs.push(AggregateOutput {
                alias: alias.clone(),
                op: *op,
                source_key: agg_source_key(binding, key),
            }),
            _ => group_keys.push(alias.clone()),
        },
        ReturnItem::Count { expression, .. } => aggs.push(AggregateOutput {
            alias: expression.clone(),
            op: AggOp::Count,
            source_key: None,
        }),
        ReturnItem::Aggregate {
            op,
            binding,
            key,
            expression,
            ..
        } => aggs.push(AggregateOutput {
            alias: expression.clone(),
            op: *op,
            source_key: agg_source_key(binding, key),
        }),
        _ => group_keys.push(item.key().to_string()),
    }
}

fn fill_return_source(item: &ReturnItem, binding: &Binding<'_>, row: &mut Map<String, Value>) {
    match item {
        ReturnItem::Aliased { item, alias } => match item.as_ref() {
            ReturnItem::Aggregate {
                binding: name, key, ..
            } => {
                if let Some(source_key) = agg_source_key(name, key) {
                    row.insert(
                        source_key.clone(),
                        field_value(binding, name.as_deref().unwrap_or(""), key.as_deref()),
                    );
                }
                row.insert(alias.clone(), Value::Null);
            }
            ReturnItem::Count { .. } => {
                row.insert(alias.clone(), json!(1));
            }
            other => {
                if let Ok((_, value)) = project_item(other, binding) {
                    row.insert(alias.clone(), value);
                }
            }
        },
        ReturnItem::Aggregate {
            binding: name,
            key,
            expression,
            ..
        } => {
            if let Some(source_key) = agg_source_key(name, key) {
                row.insert(
                    source_key.clone(),
                    field_value(binding, name.as_deref().unwrap_or(""), key.as_deref()),
                );
            }
            row.insert(expression.clone(), Value::Null);
        }
        ReturnItem::Count { expression, .. } => {
            row.insert(expression.clone(), json!(1));
        }
        other => {
            if let Ok((key, value)) = project_item(other, binding) {
                row.insert(key, value);
            }
        }
    }
}

fn project_return_from_rows(
    parsed: &ParsedCypher,
    rows: Vec<Map<String, Value>>,
) -> Vec<Map<String, Value>> {
    rows.into_iter()
        .map(|row| {
            let mut out = Map::new();
            for item in &parsed.returns {
                let key = item.key().to_string();
                let value = row.get(&key).cloned().unwrap_or(Value::Null);
                out.insert(key, value);
            }
            out
        })
        .collect()
}

fn agg_source_key(binding: &Option<String>, key: &Option<String>) -> Option<String> {
    match (binding, key) {
        (Some(binding), Some(key)) => Some(format!("{binding}.{key}")),
        (None, Some(key)) => Some(key.clone()),
        _ => None,
    }
}

fn field_value(binding: &Binding<'_>, name: &str, key: Option<&str>) -> Value {
    match key {
        Some(key) => binding
            .nodes
            .get(name)
            .and_then(|node| node.properties.get(key).cloned())
            .unwrap_or(Value::Null),
        None => binding
            .nodes
            .get(name)
            .map(|node| node_value(node))
            .unwrap_or(Value::Null),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScanCoverage {
    Complete,
    Incomplete(IncompleteReason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IncompleteReason {
    CandidateBudgetExceeded,
    MatchBudgetExceeded,
}

fn scan_coverage(
    accepted_bindings: usize,
    budget: usize,
    candidate_budget_hit: bool,
) -> ScanCoverage {
    if accepted_bindings >= budget {
        ScanCoverage::Incomplete(IncompleteReason::MatchBudgetExceeded)
    } else if candidate_budget_hit {
        ScanCoverage::Incomplete(IncompleteReason::CandidateBudgetExceeded)
    } else {
        ScanCoverage::Complete
    }
}

struct SeedCandidates {
    nodes: Vec<NodeRecord>,
    budget_hit: bool,
}

fn load_seed_nodes<G: CypherGraph>(
    store: &G,
    pattern: &NodePattern,
    filter: Option<&PropertyFilter>,
    budget: usize,
) -> Result<SeedCandidates, CypherError> {
    let query = node_query_for(pattern, filter, budget);
    let candidate_limit = query.limit.unwrap_or(budget).max(1);
    let mut nodes = store.query_nodes(query)?;
    let budget_hit = nodes.len() >= candidate_limit;
    nodes.truncate(candidate_limit);
    Ok(SeedCandidates { nodes, budget_hit })
}

struct ExecMeta {
    shape_key: String,
    decision: Option<PlannerSteeringDecision>,
    selected: String,
    native: String,
    cost: f64,
    seed_count: usize,
    edges_touched: usize,
    plan_operation: String,
    coverage: ScanCoverage,
}

fn execute_node<'a, G: CypherGraph>(
    store: &'a G,
    parsed: &ParsedCypher,
    node: &NodePattern,
    budget: usize,
) -> Result<(Vec<Binding<'a>>, ExecMeta), CypherError> {
    let filter = parsed.eq_filter();
    let query = node_query_for(node, filter.as_ref(), budget);
    let candidate_limit = query.limit.unwrap_or(budget).max(1);
    let nodes: Box<dyn Iterator<Item = Cow<'a, NodeRecord>> + 'a> =
        if let Some(nodes) = store.matching_node_refs(&query) {
            Box::new(nodes.map(Cow::Borrowed))
        } else {
            Box::new(store.query_nodes(query)?.into_iter().map(Cow::Owned))
        };
    let mut bindings = Vec::new();
    let mut seed_count = 0usize;
    let mut candidates_seen = 0usize;
    for record in nodes.take(candidate_limit) {
        candidates_seen += 1;
        if !node_matches_pattern(&record, node.label.as_deref(), &node.properties)
            || filter
                .as_ref()
                .is_some_and(|filter| !node_matches_filter(&record, filter))
        {
            continue;
        }
        seed_count += 1;
        if bindings.len() >= budget {
            continue;
        }
        let mut binding = Binding::new();
        binding.nodes.insert(node.binding.clone(), record);
        if binding_allowed(parsed, &binding) {
            bindings.push(binding);
        }
    }
    let coverage = scan_coverage(bindings.len(), budget, candidates_seen >= candidate_limit);
    Ok((
        bindings,
        ExecMeta {
            shape_key: format!("node|{}", node.label.as_deref().unwrap_or("*")),
            decision: None,
            selected: "node_scan".into(),
            native: "node_scan".into(),
            cost: seed_count as f64,
            seed_count,
            edges_touched: 0,
            plan_operation: if node.label.is_some() || !node.properties.is_empty() {
                "node_index_seek".into()
            } else {
                "node_scan".into()
            },
            coverage,
        },
    ))
}

fn execute_edge<G: CypherGraph>(
    store: &G,
    parsed: &ParsedCypher,
    edge: &EdgePattern,
    steering: Option<&PlanSteeringState>,
    cap: usize,
) -> Result<(Vec<Binding<'static>>, ExecMeta), CypherError> {
    let left_filter = parsed
        .eq_filter()
        .filter(|filter| filter.binding == edge.left.binding);
    let right_filter = parsed
        .eq_filter()
        .filter(|filter| filter.binding == edge.right.binding);
    let right_anchorable = edge.right.label.is_some() || !edge.right.properties.is_empty();
    let candidates = planner::enumerate_edge_pattern_candidates(right_anchorable);
    let shape_key = planner::edge_pattern_shape_key(
        edge.left.label.as_deref(),
        &property_keys(&edge.left, left_filter.as_ref()),
        &edge.edge_type,
        edge.right.label.as_deref(),
        &property_keys(&edge.right, right_filter.as_ref()),
    );
    let decision = steering.and_then(|state| {
        planner::steer_plan_candidates(
            &candidates,
            &state.metrics_for(&shape_key),
            PlannerSteeringPolicy {
                trial_nonce: Some(state.next_trial_nonce()),
                ..PlannerSteeringPolicy::default()
            },
        )
    });
    let native = candidates
        .iter()
        .min_by_key(|candidate| candidate.native_rank)
        .map(|candidate| candidate.candidate_id.clone())
        .unwrap_or_else(|| planner::PLAN_CANDIDATE_EXPAND_LEFT_OUT.to_string());
    let selected = decision
        .as_ref()
        .map(|item| item.selected_candidate_id.clone())
        .unwrap_or_else(|| native.clone());
    let expand_right = selected == planner::PLAN_CANDIDATE_EXPAND_RIGHT_IN;
    let (named, seed_count, edges_touched, coverage) = if expand_right {
        expand_edge(store, parsed, edge, true, cap)?
    } else {
        expand_edge(store, parsed, edge, false, cap)?
    };
    let cost = (seed_count + edges_touched) as f64;
    if let Some(state) = steering {
        state.record(&shape_key, &selected, cost, true);
    }
    Ok((
        named,
        ExecMeta {
            shape_key,
            decision,
            selected,
            native,
            cost,
            seed_count,
            edges_touched,
            plan_operation: if expand_right {
                "node_index_seek_expand_in".into()
            } else {
                "node_index_seek_expand_out".into()
            },
            coverage,
        },
    ))
}

fn expand_edge<G: CypherGraph>(
    store: &G,
    parsed: &ParsedCypher,
    edge: &EdgePattern,
    from_right: bool,
    cap: usize,
) -> Result<(Vec<Binding<'static>>, usize, usize, ScanCoverage), CypherError> {
    let (seed_pat, target_pat, dirs) = if from_right {
        (
            &edge.right,
            &edge.left,
            neighbor_direction(reverse_dir(edge.direction)),
        )
    } else {
        (&edge.left, &edge.right, neighbor_direction(edge.direction))
    };
    let seed_filter = parsed
        .eq_filter()
        .filter(|filter| filter.binding == seed_pat.binding);
    let seeds = load_seed_nodes(store, seed_pat, seed_filter.as_ref(), cap)?;
    let mut named = Vec::new();
    let mut edges_touched = 0usize;
    for seed in &seeds.nodes {
        if !node_matches_pattern(seed, seed_pat.label.as_deref(), &seed_pat.properties) {
            continue;
        }
        for direction in &dirs {
            let hits = store.neighbors(NeighborQuery {
                node_id: seed.id.clone(),
                direction: direction.clone(),
                edge_type: Some(edge.edge_type.clone()),
                include_expired: false,
            })?;
            edges_touched += hits.len();
            for hit in hits {
                let Some(target) = store.get_node(&hit.node_id)? else {
                    continue;
                };
                if !node_matches_pattern(
                    &target,
                    target_pat.label.as_deref(),
                    &target_pat.properties,
                ) {
                    continue;
                }
                let mut binding = Binding::new();
                if from_right {
                    binding
                        .nodes
                        .insert(edge.right.binding.clone(), Cow::Owned(seed.clone()));
                    binding
                        .nodes
                        .insert(edge.left.binding.clone(), Cow::Owned(target.clone()));
                } else {
                    binding
                        .nodes
                        .insert(edge.left.binding.clone(), Cow::Owned(seed.clone()));
                    binding
                        .nodes
                        .insert(edge.right.binding.clone(), Cow::Owned(target.clone()));
                }
                if let Some(path) = &edge.path_binding {
                    let (left, right) = if from_right {
                        (&target, seed)
                    } else {
                        (seed, &target)
                    };
                    binding
                        .path_nodes
                        .insert(path.clone(), vec![left.id.clone(), right.id.clone()]);
                    binding
                        .path_rels
                        .insert(path.clone(), vec![hit.edge_id.clone()]);
                }
                if !binding_allowed(parsed, &binding) {
                    continue;
                }
                named.push(binding);
                if named.len() >= cap {
                    let coverage = scan_coverage(named.len(), cap, seeds.budget_hit);
                    return Ok((named, seeds.nodes.len(), edges_touched, coverage));
                }
            }
        }
    }
    let coverage = scan_coverage(named.len(), cap, seeds.budget_hit);
    Ok((named, seeds.nodes.len(), edges_touched, coverage))
}

fn execute_chain<G: CypherGraph>(
    store: &G,
    parsed: &ParsedCypher,
    chain: &EdgeChain,
    cap: usize,
) -> Result<(Vec<Binding<'static>>, ExecMeta), CypherError> {
    let seed_filter = parsed
        .eq_filter()
        .filter(|filter| filter.binding == chain.start.binding);
    let seeds = load_seed_nodes(store, &chain.start, seed_filter.as_ref(), cap)?;
    let mut named = Vec::new();
    let mut edges_touched = 0usize;
    for seed in &seeds.nodes {
        if !node_matches_pattern(seed, chain.start.label.as_deref(), &chain.start.properties) {
            continue;
        }
        let mut binding = Binding::new();
        binding
            .nodes
            .insert(chain.start.binding.clone(), Cow::Owned(seed.clone()));
        if let Some(path) = &chain.path_binding {
            binding
                .path_nodes
                .insert(path.clone(), vec![seed.id.clone()]);
            binding.path_rels.insert(path.clone(), Vec::new());
        }
        walk_chain(
            store,
            parsed,
            chain,
            0,
            &mut binding,
            &mut named,
            &mut edges_touched,
            cap,
        )?;
        if named.len() >= cap {
            break;
        }
    }
    let coverage = scan_coverage(named.len(), cap, seeds.budget_hit);
    Ok((
        named,
        ExecMeta {
            shape_key: "edge_chain".into(),
            decision: None,
            selected: "chain_expand".into(),
            native: "chain_expand".into(),
            cost: edges_touched as f64,
            seed_count: seeds.nodes.len(),
            edges_touched,
            plan_operation: "chain_expand".into(),
            coverage,
        },
    ))
}

fn walk_chain<G: CypherGraph>(
    store: &G,
    parsed: &ParsedCypher,
    chain: &EdgeChain,
    step_index: usize,
    binding: &mut Binding<'static>,
    named: &mut Vec<Binding<'static>>,
    edges_touched: &mut usize,
    cap: usize,
) -> Result<(), CypherError> {
    if named.len() >= cap {
        return Ok(());
    }
    if step_index >= chain.steps.len() {
        if binding_allowed(parsed, binding) {
            named.push(binding.clone());
        }
        return Ok(());
    }
    let step = &chain.steps[step_index];
    let current = binding
        .nodes
        .get(&current_binding(chain, step_index))
        .cloned()
        .ok_or_else(|| CypherError::invalid("missing_chain_binding", "chain walk lost a node"))?;
    let endpoints = expand_hop(
        store,
        &current,
        &step.edge_type,
        step.direction,
        step.min,
        step.max,
        step.is_var_length,
        &step.target,
        edges_touched,
    )?;
    for (target, path_nodes, path_rels) in endpoints {
        let mut next = binding.clone();
        next.nodes
            .insert(step.target.binding.clone(), Cow::Owned(target.clone()));
        if let Some(path) = &chain.path_binding {
            next.path_nodes
                .entry(path.clone())
                .or_default()
                .extend(path_nodes);
            next.path_rels
                .entry(path.clone())
                .or_default()
                .extend(path_rels);
        }
        walk_chain(
            store,
            parsed,
            chain,
            step_index + 1,
            &mut next,
            named,
            edges_touched,
            cap,
        )?;
        if named.len() >= cap {
            return Ok(());
        }
    }
    Ok(())
}

fn current_binding(chain: &EdgeChain, step_index: usize) -> String {
    if step_index == 0 {
        chain.start.binding.clone()
    } else {
        chain.steps[step_index - 1].target.binding.clone()
    }
}

fn execute_var_length<G: CypherGraph>(
    store: &G,
    parsed: &ParsedCypher,
    var: &EdgeVarLength,
    cap: usize,
) -> Result<(Vec<Binding<'static>>, ExecMeta), CypherError> {
    let seed_filter = parsed
        .eq_filter()
        .filter(|filter| filter.binding == var.from.binding);
    let seeds = load_seed_nodes(store, &var.from, seed_filter.as_ref(), cap)?;
    let mut named = Vec::new();
    let mut edges_touched = 0usize;
    for seed in &seeds.nodes {
        if !node_matches_pattern(seed, var.from.label.as_deref(), &var.from.properties) {
            continue;
        }
        let endpoints = expand_hop(
            store,
            seed,
            &var.edge_type,
            var.direction,
            var.min,
            var.max,
            true,
            &var.to,
            &mut edges_touched,
        )?;
        for (target, path_nodes, path_rels) in endpoints {
            let mut binding = Binding::new();
            binding
                .nodes
                .insert(var.from.binding.clone(), Cow::Owned(seed.clone()));
            binding
                .nodes
                .insert(var.to.binding.clone(), Cow::Owned(target));
            if let Some(path) = &var.path_binding {
                let mut nodes = vec![seed.id.clone()];
                nodes.extend(path_nodes);
                binding.path_nodes.insert(path.clone(), nodes);
                binding.path_rels.insert(path.clone(), path_rels);
            }
            if !binding_allowed(parsed, &binding) {
                continue;
            }
            named.push(binding);
            if named.len() >= cap {
                break;
            }
        }
        if named.len() >= cap {
            break;
        }
    }
    let coverage = scan_coverage(named.len(), cap, seeds.budget_hit);
    Ok((
        named,
        ExecMeta {
            shape_key: format!("var_length|{}", var.edge_type),
            decision: None,
            selected: "variable_length_expand".into(),
            native: "variable_length_expand".into(),
            cost: edges_touched as f64,
            seed_count: seeds.nodes.len(),
            edges_touched,
            plan_operation: "variable_length_expand".into(),
            coverage,
        },
    ))
}

fn expand_hop<G: CypherGraph>(
    store: &G,
    start: &NodeRecord,
    edge_type: &str,
    direction: EdgeDirection,
    min: usize,
    max: Option<usize>,
    var_length: bool,
    target_pat: &NodePattern,
    edges_touched: &mut usize,
) -> Result<Vec<(NodeRecord, Vec<String>, Vec<String>)>, CypherError> {
    if !var_length {
        let mut out = Vec::new();
        for dir in neighbor_direction(direction) {
            let hits = store.neighbors(NeighborQuery {
                node_id: start.id.clone(),
                direction: dir,
                edge_type: Some(edge_type.to_string()),
                include_expired: false,
            })?;
            *edges_touched += hits.len();
            for hit in hits {
                let Some(node) = store.get_node(&hit.node_id)? else {
                    continue;
                };
                if node_matches_pattern(&node, target_pat.label.as_deref(), &target_pat.properties)
                {
                    out.push((node, vec![hit.node_id.clone()], vec![hit.edge_id.clone()]));
                }
            }
        }
        return Ok(out);
    }
    let max_hops = max.unwrap_or(8).max(min).min(32);
    let mut found = Vec::new();
    if min == 0 && node_matches_pattern(start, target_pat.label.as_deref(), &target_pat.properties)
    {
        found.push((start.clone(), Vec::new(), Vec::new()));
    }
    let mut frontier: Vec<(String, Vec<String>, Vec<String>)> =
        vec![(start.id.clone(), vec![start.id.clone()], Vec::new())];
    let mut visited: BTreeSet<String> = BTreeSet::from([start.id.clone()]);
    for depth in 1..=max_hops {
        let mut next = Vec::new();
        for (id, path_nodes, path_rels) in frontier {
            for dir in neighbor_direction(direction) {
                let hits = store.neighbors(NeighborQuery {
                    node_id: id.clone(),
                    direction: dir,
                    edge_type: Some(edge_type.to_string()),
                    include_expired: false,
                })?;
                *edges_touched += hits.len();
                for hit in hits {
                    if visited.contains(&hit.node_id) {
                        continue;
                    }
                    let mut next_nodes = path_nodes.clone();
                    next_nodes.push(hit.node_id.clone());
                    let mut next_rels = path_rels.clone();
                    next_rels.push(hit.edge_id.clone());
                    if depth >= min {
                        if let Some(node) = store.get_node(&hit.node_id)? {
                            if node_matches_pattern(
                                &node,
                                target_pat.label.as_deref(),
                                &target_pat.properties,
                            ) {
                                // Exclude the hop start so callers can prepend their own seed.
                                let hop_nodes = next_nodes[1..].to_vec();
                                found.push((node, hop_nodes, next_rels.clone()));
                            }
                        }
                    }
                    visited.insert(hit.node_id.clone());
                    next.push((hit.node_id, next_nodes, next_rels));
                }
            }
        }
        frontier = next;
        if frontier.is_empty() {
            break;
        }
    }
    Ok(found)
}

fn project_binding(
    parsed: &ParsedCypher,
    binding: &Binding<'_>,
) -> Result<Map<String, Value>, CypherError> {
    let mut row = Map::new();
    for item in &parsed.returns {
        let (key, value) = project_item(item, binding)?;
        row.insert(key, value);
    }
    for order in &parsed.order_by {
        if !row.contains_key(&order.expression) {
            row.insert(
                order.expression.clone(),
                resolve_order_value(binding, &order.expression),
            );
        }
    }
    Ok(row)
}

fn resolve_order_value(binding: &Binding<'_>, expression: &str) -> Value {
    if let Some((name, key)) = expression.split_once('.') {
        field_value(binding, name, Some(key))
    } else {
        binding
            .nodes
            .get(expression)
            .map(|node| node_value(node))
            .unwrap_or(Value::Null)
    }
}

fn project_item(item: &ReturnItem, binding: &Binding<'_>) -> Result<(String, Value), CypherError> {
    match item {
        ReturnItem::Variable(name) => Ok((
            name.clone(),
            binding
                .nodes
                .get(name)
                .map(|node| node_value(node))
                .unwrap_or(Value::Null),
        )),
        ReturnItem::Property {
            binding: name,
            key,
            expression,
        } => Ok((
            expression.clone(),
            binding
                .nodes
                .get(name)
                .and_then(|node| node.properties.get(key).cloned())
                .unwrap_or(Value::Null),
        )),
        ReturnItem::Count { expression, .. } => Ok((expression.clone(), json!(1))),
        ReturnItem::Path {
            binding: name,
            expression,
        } => Ok((
            expression.clone(),
            json!({
                "nodes": binding.path_nodes.get(name).cloned().unwrap_or_default(),
                "relationships": binding.path_rels.get(name).cloned().unwrap_or_default(),
            }),
        )),
        ReturnItem::PathNodes {
            binding: name,
            expression,
        } => Ok((
            expression.clone(),
            json!(binding.path_nodes.get(name).cloned().unwrap_or_default()),
        )),
        ReturnItem::PathRels {
            binding: name,
            expression,
        } => Ok((
            expression.clone(),
            json!(binding.path_rels.get(name).cloned().unwrap_or_default()),
        )),
        ReturnItem::PathLength {
            binding: name,
            expression,
        } => Ok((
            expression.clone(),
            json!(binding.path_rels.get(name).map(Vec::len).unwrap_or(0)),
        )),
        ReturnItem::Aggregate { expression, .. } => Ok((expression.clone(), Value::Null)),
        ReturnItem::Aliased { item, alias } => {
            let (_, value) = project_item(item, binding)?;
            Ok((alias.clone(), value))
        }
    }
}

fn node_value(node: &NodeRecord) -> Value {
    json!({
        "id": node.id,
        "labels": node.labels,
        "properties": node.properties,
    })
}

fn node_query_for(node: &NodePattern, filter: Option<&PropertyFilter>, limit: usize) -> NodeQuery {
    let mut query = NodeQuery {
        label: node.label.clone(),
        limit: Some(limit.max(1)),
        ..NodeQuery::default()
    };
    for (key, value) in &node.properties {
        query.properties.insert(key.clone(), value.clone());
    }
    if let Some(filter) = filter {
        if filter.binding == node.binding {
            query
                .properties
                .insert(filter.key.clone(), filter.value.clone());
        }
    }
    query
}

fn property_keys(node: &NodePattern, filter: Option<&PropertyFilter>) -> Vec<String> {
    let mut keys: Vec<String> = node.properties.keys().cloned().collect();
    if let Some(filter) = filter {
        if !keys.contains(&filter.key) {
            keys.push(filter.key.clone());
        }
    }
    keys.sort();
    keys
}

fn node_matches_filter(node: &NodeRecord, filter: &PropertyFilter) -> bool {
    node.properties.get(&filter.key) == Some(&filter.value)
}

fn binding_allowed(parsed: &ParsedCypher, binding: &Binding<'_>) -> bool {
    parsed
        .where_expr
        .as_ref()
        .is_none_or(|expr| eval_where(binding, expr) == Some(true))
}

fn eval_where(binding: &Binding<'_>, expr: &WhereExpr) -> Option<bool> {
    match expr {
        WhereExpr::Cmp {
            binding: name,
            key,
            op,
            value,
        } => {
            let node = binding.nodes.get(name)?;
            match node.properties.get(key) {
                None => None,
                Some(got) => Some(compare_values(got, value, *op)),
            }
        }
        WhereExpr::In {
            binding: name,
            key,
            values,
        } => {
            let node = binding.nodes.get(name)?;
            match node.properties.get(key) {
                None => None,
                Some(got) => Some(values.iter().any(|value| got == value)),
            }
        }
        WhereExpr::And(left, right) => {
            match (eval_where(binding, left), eval_where(binding, right)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            }
        }
        WhereExpr::Or(left, right) => match (eval_where(binding, left), eval_where(binding, right))
        {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        },
        WhereExpr::Not(inner) => eval_where(binding, inner).map(|value| !value),
    }
}

fn compare_values(left: &Value, right: &Value, op: CmpOp) -> bool {
    match op {
        CmpOp::Eq => left == right,
        CmpOp::Ne => left != right,
        CmpOp::Lt | CmpOp::Le | CmpOp::Gt | CmpOp::Ge => {
            let Some(ord) = value_ord(left, right) else {
                return false;
            };
            match op {
                CmpOp::Lt => ord.is_lt(),
                CmpOp::Le => ord.is_le(),
                CmpOp::Gt => ord.is_gt(),
                CmpOp::Ge => ord.is_ge(),
                _ => false,
            }
        }
    }
}

fn value_ord(left: &Value, right: &Value) -> Option<std::cmp::Ordering> {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) => a.as_f64()?.partial_cmp(&b.as_f64()?),
        (Value::String(a), Value::String(b)) => Some(a.cmp(b)),
        _ => None,
    }
}

fn reverse_dir(direction: EdgeDirection) -> EdgeDirection {
    match direction {
        EdgeDirection::Out => EdgeDirection::In,
        EdgeDirection::In => EdgeDirection::Out,
        EdgeDirection::Both => EdgeDirection::Both,
    }
}

impl CypherGraph for InMemoryGraphStore {
    fn get_node(&self, id: &str) -> Result<Option<NodeRecord>, GraphStoreError> {
        Ok(InMemoryGraphStore::get_node(self, id).cloned())
    }

    fn query_nodes(&self, query: NodeQuery) -> Result<Vec<NodeRecord>, GraphStoreError> {
        Ok(InMemoryGraphStore::query_nodes(self, query))
    }

    fn matching_node_refs(
        &self,
        query: &NodeQuery,
    ) -> Option<Box<dyn Iterator<Item = &NodeRecord> + '_>> {
        GraphRead::query_node_refs(self, query)
    }

    fn neighbors(&self, query: NeighborQuery) -> Result<Vec<NeighborHit>, GraphStoreError> {
        Ok(InMemoryGraphStore::neighbors(self, query))
    }

    fn graph_version(&self) -> Result<u64, GraphStoreError> {
        Ok(self.stats().version)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_cypher_pest;
    use rustyred_thg_core::{EdgeRecord, NodeRecord};
    use std::collections::BTreeMap;

    fn fixture() -> InMemoryGraphStore {
        let mut store = InMemoryGraphStore::new();
        for (id, name, n) in [("a", "Ada", 1), ("b", "Grace", 2), ("c", "Kay", 3)] {
            store
                .upsert_node(NodeRecord::new(
                    id,
                    ["Person"],
                    json!({"name": name, "n": n}),
                ))
                .unwrap();
        }
        store
            .upsert_edge(EdgeRecord::new("e1", "a", "KNOWS", "b", json!({})))
            .unwrap();
        store
            .upsert_edge(EdgeRecord::new("e2", "b", "KNOWS", "c", json!({})))
            .unwrap();
        store
    }

    fn run(store: &InMemoryGraphStore, query: &str) -> ReadOutcome {
        let parsed = parse_cypher_pest(query, &BTreeMap::new()).unwrap();
        execute_read(store, &parsed, None, 200).unwrap()
    }

    struct OwnedOnly<'a>(&'a InMemoryGraphStore);

    impl CypherGraph for OwnedOnly<'_> {
        fn get_node(&self, id: &str) -> Result<Option<NodeRecord>, GraphStoreError> {
            Ok(self.0.get_node(id).cloned())
        }

        fn query_nodes(&self, query: NodeQuery) -> Result<Vec<NodeRecord>, GraphStoreError> {
            Ok(self.0.query_nodes(query))
        }

        fn neighbors(&self, query: NeighborQuery) -> Result<Vec<NeighborHit>, GraphStoreError> {
            Ok(self.0.neighbors(query))
        }

        fn graph_version(&self) -> Result<u64, GraphStoreError> {
            Ok(self.0.stats().version)
        }
    }

    fn item_store(count: usize) -> InMemoryGraphStore {
        let mut store = InMemoryGraphStore::new();
        for rank in 0..count {
            store
                .upsert_node(NodeRecord::new(
                    format!("item-{rank:05}"),
                    ["Item"],
                    json!({ "rank": rank }),
                ))
                .unwrap();
        }
        store
    }

    fn execute_with_cap<G: CypherGraph>(
        store: &G,
        query: &str,
        row_cap: usize,
    ) -> Result<ReadOutcome, CypherError> {
        let parsed = parse_cypher_pest(query, &BTreeMap::new()).unwrap();
        execute_read(store, &parsed, None, row_cap)
    }

    #[test]
    fn owned_query_adapter_preserves_filtering_and_row_budget() {
        let store = fixture();
        let out = execute_with_cap(
            &OwnedOnly(&store),
            "MATCH (n:Person) WHERE n.n > 1 RETURN n.name",
            1,
        )
        .unwrap();
        assert_eq!(out.rows, vec![vec![json!("Grace")]]);
        assert_eq!(out.seed_count, 3);
        assert_eq!(out.total_available, 2);
        assert!(out.truncated);
    }

    #[test]
    fn executes_boolean_where() {
        let store = fixture();
        let out = run(
            &store,
            "MATCH (n:Person) WHERE n.n > 1 AND n.n <= 3 RETURN n.name",
        );
        assert_eq!(out.rows.len(), 2);
    }

    #[test]
    fn executes_inbound_edge() {
        let store = fixture();
        let out = run(&store, "MATCH (a:Person)<-[:KNOWS]-(b:Person) RETURN a, b");
        assert!(!out.rows.is_empty());
    }

    #[test]
    fn executes_in_predicate() {
        let store = fixture();
        let out = run(
            &store,
            "MATCH (n:Person) WHERE n.name IN ['Ada', 'Kay'] RETURN n",
        );
        assert_eq!(out.rows.len(), 2);
    }

    #[test]
    fn executes_var_length_chain() {
        let store = fixture();
        let out = run(
            &store,
            "MATCH (a:Person {name: 'Ada'})-[:KNOWS*1..2]->(b:Person) RETURN b",
        );
        assert_eq!(out.rows.len(), 2);
    }

    #[test]
    fn executes_path_projection_and_alias() {
        let store = fixture();
        let out = run(
            &store,
            "MATCH p = (a:Person {name: 'Ada'})-[:KNOWS]->(b:Person) RETURN length(p) AS hops, nodes(p) AS ns",
        );
        assert_eq!(out.columns, vec!["hops".to_string(), "ns".to_string()]);
        assert_eq!(out.rows[0][0], json!(1));
        assert_eq!(out.rows[0][1], json!(["a", "b"]));
    }

    #[test]
    fn executes_inbound_var_length() {
        let store = fixture();
        let out = run(
            &store,
            "MATCH (a:Person {name: 'Kay'})<-[:KNOWS*1..2]-(b:Person) RETURN b.name",
        );
        assert_eq!(out.rows.len(), 2);
    }

    #[test]
    fn executes_distinct() {
        let store = fixture();
        let out = run(&store, "MATCH (n:Person) RETURN DISTINCT n");
        assert_eq!(out.rows.len(), 3);
    }

    #[test]
    fn executes_count_as_one_row() {
        let store = fixture();
        let out = run(&store, "MATCH (n:Person) RETURN count(n)");
        assert_eq!(out.columns, vec!["count(n)".to_string()]);
        assert_eq!(out.rows, vec![vec![json!(3)]]);
    }

    #[test]
    fn executes_with_group_and_count() {
        let store = fixture();
        let out = run(
            &store,
            "MATCH (n:Person) WITH n.name AS name, count(n) AS c RETURN name, c",
        );
        assert_eq!(out.columns, vec!["name".to_string(), "c".to_string()]);
        assert_eq!(out.rows.len(), 3);
        assert!(out.rows.iter().all(|row| row[1] == json!(1)));
    }

    #[test]
    fn executes_order_by_and_limit() {
        let store = fixture();
        let out = run(
            &store,
            "MATCH (n:Person) RETURN n.name ORDER BY n.n DESC LIMIT 1",
        );
        assert_eq!(out.rows, vec![vec![json!("Kay")]]);
        assert!(!out.truncated);
    }

    #[test]
    fn residual_where_is_not_prefix_truncated() {
        let mut store = InMemoryGraphStore::new();
        for i in 0..40 {
            store
                .upsert_node(NodeRecord::new(
                    format!("p{i}"),
                    ["Person"],
                    json!({ "name": format!("n{i}"), "n": i }),
                ))
                .unwrap();
        }
        let parsed = parse_cypher_pest(
            "MATCH (n:Person) WHERE n.n > 35 RETURN n.name",
            &BTreeMap::new(),
        )
        .unwrap();
        let out = execute_read(&store, &parsed, None, 5).unwrap();
        assert_eq!(out.rows.len(), 4);
    }

    #[test]
    fn zero_hop_range_emits_seed() {
        let store = fixture();
        let out = run(
            &store,
            "MATCH (a:Person {name: 'Ada'})-[:KNOWS*0..0]->(b:Person) RETURN b.name",
        );
        assert_eq!(out.rows, vec![vec![json!("Ada")]]);
    }

    #[test]
    fn not_missing_property_does_not_keep_the_row() {
        let store = fixture();
        let out = run(&store, "MATCH (n:Person) WHERE NOT n.missing = 1 RETURN n");
        assert!(out.rows.is_empty());
    }

    #[test]
    fn var_length_relationships_use_edge_ids() {
        let store = fixture();
        let out = run(
            &store,
            "MATCH p = (a:Person {name: 'Ada'})-[:KNOWS*1..1]->(b:Person) RETURN relationships(p)",
        );
        assert_eq!(out.rows[0][0], json!(["e1"]));
    }

    fn assert_complete_selective_queries<G: CypherGraph>(
        store: &G,
        max_rank: usize,
        row_cap: usize,
    ) {
        let projection = execute_with_cap(
            store,
            &format!(
                "MATCH (n:Item) WHERE n.rank > {} RETURN n.rank",
                max_rank - 1
            ),
            row_cap,
        )
        .unwrap();
        assert_eq!(projection.rows, vec![vec![json!(max_rank)]]);
        assert!(!projection.truncated);
        assert_eq!(projection.total_available, 1);

        let empty = execute_with_cap(
            store,
            &format!("MATCH (n:Item) WHERE n.rank > {} RETURN n.rank", max_rank),
            row_cap,
        )
        .unwrap();
        assert!(empty.rows.is_empty());
        assert!(!empty.truncated);
        assert_eq!(empty.total_available, 0);

        let aggregate = execute_with_cap(
            store,
            &format!(
                "MATCH (n:Item) WHERE n.rank >= {} RETURN count(n) AS total, sum(n.rank) AS sum",
                max_rank - 1
            ),
            row_cap,
        )
        .unwrap();
        assert_eq!(
            aggregate.rows,
            vec![vec![json!(2), json!(max_rank + (max_rank - 1))]]
        );
        assert!(!aggregate.truncated);

        let ordered = execute_with_cap(
            store,
            &format!(
                "MATCH (n:Item) WHERE n.rank >= {} RETURN n.rank ORDER BY n.rank DESC",
                max_rank - 1
            ),
            row_cap,
        )
        .unwrap();
        assert_eq!(
            ordered.rows,
            vec![vec![json!(max_rank)], vec![json!(max_rank - 1)]]
        );
        assert!(!ordered.truncated);
    }

    fn assert_over_budget_selective_queries_refuse<G: CypherGraph>(
        store: &G,
        threshold: usize,
        row_cap: usize,
    ) {
        for query in [
            format!("MATCH (n:Item) WHERE n.rank > {threshold} RETURN n.rank"),
            format!(
                "MATCH (n:Item) WHERE n.rank > {threshold} RETURN count(n) AS total, sum(n.rank) AS sum"
            ),
            format!(
                "MATCH (n:Item) WHERE n.rank >= {} RETURN n.rank ORDER BY n.rank DESC",
                threshold.saturating_sub(2)
            ),
        ] {
            let err = execute_with_cap(store, &query, row_cap)
                .expect_err(&format!("expected exactness refusal for `{query}`"));
            assert_eq!(err.code, "exactness_budget_exceeded", "query: {query}");
        }
    }

    #[test]
    fn selective_query_within_budget_reports_complete_for_borrowed_and_owned_adapters() {
        let store = item_store(200);
        assert_complete_selective_queries(&store, 199, 50);
        assert_complete_selective_queries(&OwnedOnly(&store), 199, 50);
    }

    #[test]
    fn selective_query_at_and_beyond_candidate_budget_for_borrowed_and_owned_adapters() {
        // Exactly at the reviewed 10,000-candidate exactness budget (ranks 0..=9999).
        let mut store = item_store(10_000);
        assert_complete_selective_queries(&store, 9_999, 1_000);
        assert_complete_selective_queries(&OwnedOnly(&store), 9_999, 1_000);

        // One beyond budget (10,001 items, ranks 0..=10000).
        store
            .upsert_node(NodeRecord::new(
                "item-10000",
                ["Item"],
                json!({ "rank": 10_000 }),
            ))
            .unwrap();
        assert_over_budget_selective_queries_refuse(&store, 9_999, 1_000);
        assert_over_budget_selective_queries_refuse(&OwnedOnly(&store), 9_999, 1_000);
        assert_over_budget_selective_queries_refuse(&store, 10_000, 1_000);
        assert_over_budget_selective_queries_refuse(&OwnedOnly(&store), 10_000, 1_000);

        // Over budget (10,002 items, ranks 0..=10001): matches the RC-04 repro shape.
        store
            .upsert_node(NodeRecord::new(
                "item-10001",
                ["Item"],
                json!({ "rank": 10_001 }),
            ))
            .unwrap();
        assert_over_budget_selective_queries_refuse(&store, 10_000, 1_000);
        assert_over_budget_selective_queries_refuse(&OwnedOnly(&store), 10_000, 1_000);

        // Raising row_cap to cover the candidate set restores proven completeness.
        assert_complete_selective_queries(&store, 10_001, 10_002);
        assert_complete_selective_queries(&OwnedOnly(&store), 10_001, 10_002);
    }

    #[test]
    fn edge_chain_and_var_length_track_seed_candidate_exhaustion() {
        let mut store = item_store(20);
        store
            .upsert_edge(EdgeRecord::new(
                "rel-1",
                "item-00019",
                "REL",
                "item-00018",
                json!({}),
            ))
            .unwrap();
        store
            .upsert_edge(EdgeRecord::new(
                "rel-2",
                "item-00018",
                "REL",
                "item-00017",
                json!({}),
            ))
            .unwrap();

        for query in [
            "MATCH (a:Item)-[:REL]->(b:Item) RETURN a.rank, b.rank",
            "MATCH (a:Item)-[:REL]->(b:Item)-[:REL]->(c:Item) RETURN a.rank, c.rank",
            "MATCH (a:Item)-[:REL*1..2]->(b:Item) RETURN a.rank, b.rank",
        ] {
            let truncated_out = execute_with_cap(&store, query, 5).unwrap();
            assert!(truncated_out.rows.is_empty(), "query: {query}");
            assert!(
                truncated_out.truncated,
                "seed-capped pattern query must not report empty + untruncated: {query}"
            );

            let complete_out = execute_with_cap(&store, query, 20).unwrap();
            assert!(!complete_out.rows.is_empty(), "query: {query}");
            assert!(!complete_out.truncated, "query: {query}");
        }

        // Non-anchor equality WHERE on an edge target uses wide-scan exactness semantics.
        let target_eq = execute_with_cap(
            &store,
            "MATCH (a:Item)-[:REL]->(b:Item) WHERE b.rank = 18 RETURN a.rank",
            5,
        )
        .unwrap();
        assert_eq!(target_eq.rows, vec![vec![json!(19)]]);
        assert!(!target_eq.truncated);
    }

    #[test]
    fn unfiltered_owned_adapter_reports_truncation_when_candidates_hit_limit() {
        struct UnfilteredOwned<'a>(&'a InMemoryGraphStore);

        impl CypherGraph for UnfilteredOwned<'_> {
            fn get_node(&self, id: &str) -> Result<Option<NodeRecord>, GraphStoreError> {
                Ok(self.0.get_node(id).cloned())
            }

            fn query_nodes(&self, query: NodeQuery) -> Result<Vec<NodeRecord>, GraphStoreError> {
                // Intentionally ignore query.properties to exercise candidate exhaustion
                // when post-query filtering rejects every candidate in the prefix.
                Ok(self.0.query_nodes(NodeQuery {
                    label: query.label,
                    limit: query.limit,
                    ..NodeQuery::default()
                }))
            }

            fn neighbors(&self, query: NeighborQuery) -> Result<Vec<NeighborHit>, GraphStoreError> {
                Ok(self.0.neighbors(query))
            }

            fn graph_version(&self) -> Result<u64, GraphStoreError> {
                Ok(self.0.stats().version)
            }
        }

        let store = item_store(20);
        let out = execute_with_cap(
            &UnfilteredOwned(&store),
            "MATCH (n:Item) WHERE n.rank = 19 RETURN n.rank",
            5,
        )
        .unwrap();
        assert!(out.rows.is_empty());
        assert!(
            out.truncated,
            "candidate limit hit must report truncation even when accepted bindings are empty"
        );
    }
}
