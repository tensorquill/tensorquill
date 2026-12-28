//! Recover recorded names, including entries held aside in extra_json.
use bytes::Bytes;
use serde_json::value::RawValue;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

use super::super::{
    cells::{text, Cell},
    integer, SCAN_BATCH_ROWS,
};
use super::inventory::Part;
use super::{
    structured::{self, number},
    Entries, Key, Position, Scope,
};
use parquet::arrow::{
    arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder},
    ProjectionMask,
};

/// Keep the presence of ordinary integer scalars even outside f64 range.
/// A null placeholder cannot validate a mirrored structured value.
fn extras(text: &str, extra: &mut Map<String, Value>, wide: &mut BTreeSet<String>) -> bool {
    let Ok(fields) = serde_json::from_str::<BTreeMap<String, &RawValue>>(text) else {
        return false;
    };
    let mut valid = true;
    for (k, raw) in fields {
        let value = match k.as_str() {
            // Identity comes from the physical row. Only the presence of a stray
            // sequence on a training record matters to the measurement reader.
            "schema_version" | "record_version" | "run_id" | "rank" | "attempt" | "step" | "record" => continue,
            "seq" => Some(Value::Null),
            "scalars" => serde_json::from_str::<BTreeMap<String, &RawValue>>(raw.get())
                .ok()
                .map(|fields| {
                    let mut values = Map::new();
                    for (name, raw) in fields {
                        let digits = raw.get().trim_start_matches('-');
                        let value = if digits.len() >= 19
                            && digits.bytes().all(|c| c.is_ascii_digit())
                            && raw.get().parse::<i64>().is_err()
                        {
                            if digits.len() <= 4300 {
                                wide.insert(name.clone());
                            }
                            Value::Null
                        } else {
                            serde_json::from_str(raw.get()).unwrap_or_default()
                        };
                        values.insert(name, value);
                    }
                    Value::Object(values)
                }),
            "measurements" => Some(structured::parse(raw.get()).unwrap_or_default()),
            _ => serde_json::from_str(raw.get()).ok(),
        };
        if let Some(v) = value {
            extra.insert(k, v);
        } else {
            valid = false;
        }
    }
    valid
}

/// Charge the expanded representation before building a JSON tree. A string
/// view can reference the same dictionary page any number of times.
struct Work {
    row: usize,
    part: usize,
}

impl std::io::Write for Work {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.take(bytes.len()).map_err(std::io::Error::other)?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Work {
    fn take(&mut self, n: usize) -> Result<(), &'static str> {
        self.row = self.row.checked_sub(n).ok_or("limit")?;
        self.part = self.part.checked_sub(n).ok_or("limit")?;
        Ok(())
    }
}

/// A dictionary of long names or JSON objects should occupy its own bytes
/// while decoding, even when nested in a map with many repeated entries.
fn as_views(field: &arrow::datatypes::FieldRef) -> arrow::datatypes::FieldRef {
    use arrow::datatypes::DataType;
    let data = match field.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 => DataType::Utf8View,
        DataType::List(f) => DataType::List(as_views(f)),
        DataType::LargeList(f) => DataType::LargeList(as_views(f)),
        DataType::Map(f, sorted) => DataType::Map(as_views(f), *sorted),
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(as_views).collect()),
        _ => return field.clone(),
    };
    field.as_ref().clone().with_data_type(data).into()
}

pub(super) fn read(bytes: Bytes, run: &str, part: &Part, entries: &mut Entries) -> Result<(), &'static str> {
    let scope = part.scope;
    let cut = part.cut;
    let names = [
        "run_id",
        "attempt",
        "rank",
        "step",
        "seq",
        "scalars",
        "extra_json",
        "layers",
        "grad_norm",
        "weight_norm",
        "clip_grad_norm",
        "grad_scale",
        "step_time",
        "data_wait",
        "step_skipped",
        "lr",
        "grad_norms",
        "weight_norms",
        "update_rms",
        "moe_counts",
        "moe_top_k",
        "moe_stats",
        "probe_maps",
        "probe_histograms",
        "replica_spread",
        "probe_json",
        "system_json",
        "data_json",
        "checkpoint_json",
        "record_version",
        "weights_unchanged",
    ];
    let trailer = bytes.last_chunk::<8>().ok_or("unreadable")?;
    if &trailer[4..] != b"PAR1" {
        return Err("unreadable");
    }
    if u32::from_le_bytes(trailer[..4].try_into().unwrap()) > 4 * 1024 * 1024 {
        return Err("limit");
    }
    let meta = ArrowReaderMetadata::load(&bytes, ArrowReaderOptions::new().with_skip_arrow_metadata(true))
        .map_err(|_| "unreadable")?;
    let fields = meta.schema().fields().iter().map(as_views).collect::<Vec<_>>();
    let schema = arrow::datatypes::Schema::new(fields);
    let options = ArrowReaderOptions::new().with_schema(schema.into());
    let metadata = ArrowReaderMetadata::try_new(meta.metadata().clone(), options).map_err(|_| "unreadable")?;
    let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(bytes, metadata);
    let size = builder
        .metadata()
        .row_groups()
        .iter()
        .try_fold(0i64, |sum, g| sum.checked_add(g.total_byte_size()));
    if !size.is_some_and(|v| (0..=128 * 1024 * 1024).contains(&v))
        || builder.metadata().file_metadata().num_rows() > 1_000_000
    {
        return Err("limit");
    }
    let projection = ProjectionMask::columns(builder.parquet_schema(), names);
    for group in builder.metadata().row_groups() {
        let mut values = 0;
        let mut page_bytes = 0;
        for (i, column) in group.columns().iter().enumerate() {
            if !projection.leaf_included(i) {
                continue;
            }
            if !(0..=1_048_576).contains(&column.num_values())
                || !(0..=128 * 1024 * 1024).contains(&column.uncompressed_size())
            {
                return Err("limit");
            }
            values += column.num_values();
            page_bytes += column.uncompressed_size();
            if values > 1_048_576 || page_bytes > 128 * 1024 * 1024 {
                return Err("limit");
            }
        }
    }
    let mut work = Work {
        row: 0,
        part: 64 * 1024 * 1024,
    };
    let reader = builder
        .with_projection(projection)
        .with_batch_size(SCAN_BATCH_ROWS)
        .build()
        .map_err(|_| "unreadable")?;
    let mut count = 0;
    let mut range = (i64::MAX, i64::MIN);
    for batch in reader {
        let batch = batch.map_err(|_| "unreadable")?;
        if batch.get_array_memory_size() > 128 * 1024 * 1024 {
            return Err("limit");
        }
        let schema = batch.schema();
        let seq_column = schema.index_of("seq").ok();
        let nulls = batch.columns().iter().map(|c| c.logical_nulls()).collect::<Vec<_>>();
        for at in 0..batch.num_rows() {
            let present = |i: usize| nulls[i].as_ref().is_none_or(|v| v.is_valid(at));
            work.row = 1024 * 1024;
            let num = |name| integer(batch.column_by_name(name)?.as_ref(), at);
            let step = num("step").ok_or("unreadable")?;
            let seq = seq_column
                .filter(|&i| present(i))
                .map(|i| integer(batch.column(i).as_ref(), at).ok_or("unreadable"))
                .transpose()?;
            if part.scalar != seq.is_some()
                || batch
                    .column_by_name("run_id")
                    .is_some_and(|a| text(a.as_ref(), at) != Some(run))
                || batch.column_by_name("rank").is_some() && num("rank") != Some(i64::from(scope.rank))
                || batch.column_by_name("attempt").is_some() && num("attempt") != Some(scope.attempt)
            {
                return Err("unreadable");
            }
            count += 1;
            let coordinate = seq.unwrap_or(step);
            range = (range.0.min(coordinate), range.1.max(coordinate));
            let pos = Position {
                step,
                seq,
                ordinal: None,
                time: None,
                omitted: 0,
            };
            let mut row = Map::new();
            let mut extra = Map::new();
            let mut wide = BTreeSet::new();
            for (i, (field, column)) in schema.fields().iter().zip(batch.columns()).enumerate() {
                if !present(i) || matches!(field.name().as_str(), "run_id" | "rank" | "attempt" | "step" | "seq") {
                    continue;
                }
                let name = field.name().as_str();
                if name.ends_with("_json") {
                    work.take(text(column.as_ref(), at).map_or(0, str::len))?;
                } else {
                    serde_json::to_writer(&mut work, &Cell(column.as_ref(), at)).map_err(|_| "limit")?;
                }
                if name == "extra_json" {
                    if !text(column.as_ref(), at).is_some_and(|s| extras(s, &mut extra, &mut wide)) {
                        entries.add(Key::new(scope, "column", name).refused("unreadable"), pos, cut);
                    }
                    continue;
                }
                let value = serde_json::to_value(Cell(column.as_ref(), at)).unwrap_or(Value::Null);
                if let Some(key) = name.strip_suffix("_json") {
                    match value.as_str().and_then(|text| serde_json::from_str(text).ok()) {
                        Some(v) => {
                            row.insert(key.into(), v);
                        }
                        _ => entries.add(Key::new(scope, "column", name).refused("unreadable"), pos, cut),
                    }
                } else {
                    row.insert(if name == "moe_counts" { "moe" } else { name }.into(), value);
                }
            }
            for (name, v) in extra {
                if let (Some(prior), Some(aside)) = (row.get_mut(&name).and_then(Value::as_object_mut), v.as_object()) {
                    for (entity, value) in aside {
                        if let (Some(fields), Some(missing)) =
                            (prior.get_mut(entity).and_then(Value::as_object_mut), value.as_object())
                        {
                            fields.extend(missing.clone());
                        } else {
                            prior.insert(entity.clone(), value.clone());
                        }
                    }
                } else {
                    row.insert(name, v);
                }
            }
            from_record(Value::Object(row), &wide, scope, pos, cut, entries);
            if entries.bytes > super::index::CACHE_BYTES {
                return Err("limit");
            }
        }
    }
    if range != (part.first, part.last) || part.rows.is_some_and(|n| n != count) {
        return Err("unreadable");
    }
    Ok(())
}

fn population(whole: &Value) -> String {
    json!({"population": if whole == true {"job"} else {"rank"}}).to_string()
}

fn replica_group(data: &Value, rank: i32) -> Option<Value> {
    let group = data["group"].as_array()?;
    let mut seen = std::collections::BTreeSet::new();
    for id in group {
        let id = i32::try_from(id.as_u64()?).ok()?;
        if !seen.insert(id) {
            return None;
        }
    }
    if !seen.contains(&rank) {
        return None;
    }
    Some(json!(group))
}

fn spread(mut key: Key, value: &Value, row: &Value, rank: i32) -> Key {
    key.kind = "vector";
    let Some(values) = value
        .as_array()
        .filter(|v| matches!(v.len(), 2 | 3) && v.iter().all(number))
    else {
        return key.refused("invalid");
    };
    let group = if let Some(data) = row.get("replica_spread_scope") {
        let Some(group) = replica_group(data, rank) else {
            return key.refused("invalid");
        };
        let Some(launch) = data["launch"].as_str().filter(|s| !s.is_empty()) else {
            return key.refused("invalid");
        };
        key.launch = Some(crate::proof::sha256(launch.as_bytes()));
        group
    } else {
        Value::Null
    };
    key.semantics = json!({"shape":[values.len()],"group":group}).to_string();
    key
}

fn from_record(
    row: Value,
    wide: &BTreeSet<String>,
    scope: Scope,
    pos: Position,
    cut: Option<i64>,
    entries: &mut Entries,
) {
    let empty = Map::new();
    let scalars = row["scalars"].as_object().unwrap_or(&empty);
    if row.get("measurements").is_some() && structured::collect(&row, scope, pos, cut, scalars, entries) {
        return;
    }
    let key = |family, name: &str| {
        let mut k = Key::new(scope, family, name);
        k.version = row["record_version"].as_i64();
        k
    };
    let mut add = |k: Key| entries.add(k, pos, cut);
    for (name, value) in scalars {
        let mut k = key("scalar", name);
        k.semantics = population(&row["whole"]);
        add(if number(value) || wide.contains(name) {
            k
        } else {
            k.refused("unreadable")
        });
    }
    if pos.seq.is_some() {
        return;
    }
    for field in [
        "grad_norm",
        "weight_norm",
        "grad_scale",
        "clip_grad_norm",
        "microbatches",
        "clip_calls",
        "step_time",
        "data_wait",
        "step_skipped",
    ] {
        let Some(value) = row.get(field) else { continue };
        let mut k = key("training", field);
        if field == "clip_grad_norm" {
            k.semantics = population(&row["clip_grad_norm_whole"]);
        }
        if matches!(field, "step_time" | "data_wait") {
            k.semantics = json!({"units":"s"}).to_string();
        }
        add(
            if (field == "step_skipped" && value.is_boolean()) || (field != "step_skipped" && number(value)) {
                k
            } else {
                k.refused("unreadable")
            },
        );
    }
    if let Some(values) = row["lr"].as_array() {
        for (group, lr) in values.iter().enumerate() {
            let mut k = key("training", "lr");
            k.entity = Some(group.to_string());
            add(if number(lr) { k } else { k.refused("unreadable") });
        }
    }
    if let Some(loss) = row.get("training_loss") {
        let name = loss["name"].as_str().unwrap_or("");
        let mut k = key("backward", name);
        k.semantics = json!({"reduction":"sum","population":"rank"}).to_string();
        if name.trim().is_empty() || !loss["contributions"].as_i64().is_some_and(|v| v > 0) || !number(&loss["value"]) {
            k = k.refused("invalid");
        }
        add(k);
    } else if row["training_loss_requested"] == true {
        add(key("backward", "training_loss").refused("unavailable"))
    }
    for column in [
        "grad_norms",
        "weight_norms",
        "update_rms",
        "replica_spread",
        "moe",
        "moe_left_out",
        "moe_unassigned",
        "layers_not_read",
        "weights_not_read",
        "grads_not_read",
        "update_not_read",
        "moe_refused",
        "token_entropy_refused",
    ] {
        for (entity, value) in row[column].as_object().unwrap_or(&empty) {
            let mut k = match column {
                "moe_unassigned" => {
                    let mut k = key("router", column);
                    k.semantics = json!({"units":"count"}).to_string();
                    if value.as_i64().is_some_and(|n| n >= 0) {
                        k
                    } else {
                        k.refused("invalid")
                    }
                }
                "moe" | "moe_left_out" => {
                    let mut k = key("router", if column == "moe" { "counts" } else { column });
                    k.kind = "vector";
                    if let Some(counts) = value.as_array().filter(|v| {
                        !v.is_empty()
                            && v.len() <= super::super::ROUTER_EXPERTS
                            && v.iter().all(|x| x.as_i64().is_some_and(|n| n >= 0))
                    }) {
                        let mut properties = json!({"units":"count","axes":["expert"],"shape":[counts.len()],
                            "top_k":row["moe_top_k"][entity].as_u64()});
                        if column == "moe" {
                            properties["no_tokens"] = json!(counts.iter().all(|v| v == 0));
                        } else if row["moe"][entity].as_array().is_some_and(|v| v.len() != counts.len()) {
                            k = k.refused("invalid");
                        }
                        k.semantics = properties.to_string();
                    } else {
                        k = k.refused("refused")
                    }
                    k
                }
                "moe_refused" => key("router", "counts").refused("refused"),
                "token_entropy_refused" => key("router", "token_entropy").refused("refused"),
                "layers_not_read" => key("layer", "layers").refused("refused"),
                "grads_not_read" => key("parameter", "grad_norms").refused("refused"),
                "update_not_read" => key("parameter", "update_rms").refused("refused"),
                "weights_not_read" => key("parameter", "weight_norms").refused("refused"),
                "replica_spread" => spread(key("replica", column), value, &row, scope.rank),
                _ => {
                    let k = key("parameter", column);
                    if number(value) {
                        k
                    } else {
                        k.refused("unreadable")
                    }
                }
            };
            k.entity = Some(entity.clone());
            add(k);
        }
    }
    for (column, family) in [
        ("layers", "layer"),
        ("moe_stats", "router"),
        ("token_entropy", "router"),
    ] {
        for (entity, v) in row[column].as_object().unwrap_or(&empty) {
            let mut properties = json!({});
            if family == "router" {
                for field in ["called", "held"] {
                    if let Some(flag) = v[field].as_bool() {
                        properties[field] = json!(flag);
                    }
                }
                if column == "moe_stats"
                    && (v["called"] == false || v["held"] == true)
                    && v.as_object().is_some_and(|fields| !fields.values().any(number))
                {
                    let mut k = key("router", "moe_stats");
                    k.kind = "summary";
                    k.entity = Some(entity.clone());
                    k.semantics = properties.to_string();
                    add(k.refused(if v["held"] == true { "held" } else { "not_run" }));
                }
                if column == "token_entropy" {
                    if v["mean"].is_null() && v["tokens"] == 0 {
                        let mut k = key("router", "token_entropy");
                        k.entity = Some(entity.clone());
                        k.semantics = properties.to_string();
                        add(k.refused(if v["held"] == true { "held" } else { "no_tokens" }));
                    } else {
                        match v.get("scoring").map(Value::as_str) {
                            Some(Some("sigmoid")) => properties["scoring"] = json!("sigmoid"),
                            None | Some(Some("softmax")) => properties["scoring"] = json!("softmax"),
                            _ => {
                                let mut k = key("router", "token_entropy");
                                k.entity = Some(entity.clone());
                                add(k.refused("invalid"));
                                continue;
                            }
                        }
                    }
                }
            }
            for (field, value) in v.as_object().unwrap_or(&empty) {
                if family == "router" && matches!(field.as_str(), "called" | "held" | "scoring") {
                    continue;
                }
                if value.is_null() {
                    continue;
                }
                let mut k = key(
                    family,
                    if column == "token_entropy" && field == "mean" {
                        "token_entropy"
                    } else {
                        field
                    },
                );
                k.entity = Some(entity.clone());
                k.semantics = properties.to_string();
                add(if number(value) { k } else { k.refused("invalid") });
            }
        }
    }
    for column in [
        "data",
        "checkpoint",
        "weights_unchanged",
        "loss_weighting",
        "step_skipped_part",
        "batch_plan",
        "batch_units",
    ] {
        if row.get(column).is_some() {
            let mut k = key("training", column);
            k.kind = "summary";
            add(k);
        }
    }
    if let Some(data) = row.get("frozen_weights") {
        add(frozen(key("training", "frozen_check"), data));
    }
    if let Some(data) = row.get("replica") {
        scheduled_replica(key("replica", "replica"), data, scope.rank, &mut add);
    }
    probe(&row, scope, &mut add);
    let mut emit = |k: Key, p: Position| entries.add(k, p, cut);
    if let Some(system) = row.get("system") {
        super::device::collect(system, scope, pos, &mut emit);
    }
    if let Some(data) = row.get("clipping") {
        clips(data, &row, scope, pos, emit);
    }
}

fn scheduled_replica(mut key: Key, data: &Value, rank: i32, add: &mut impl FnMut(Key)) {
    key.kind = "vector";
    key.version = data["v"].as_i64();
    if key.version != Some(1) {
        add(key.refused("unsupported_version"));
        return;
    }
    let Some(group) = replica_group(data, rank) else {
        add(key.refused("invalid"));
        return;
    };
    let launch_state = match data.get("launch") {
        None => "unstated",
        Some(Value::Null) => "unknown",
        Some(_) => "known",
    };
    key.semantics = json!({"group":group,"launch_state":launch_state}).to_string();
    // Keep method identities without indexing the launch token or producer strings.
    let methods = ["launch", "device", "projection", "signature"]
        .into_iter()
        .filter_map(|field| data.get(field).map(|v| (field, v)))
        .collect::<Vec<_>>();
    if methods
        .iter()
        .any(|(_, v)| !v.is_null() && v.as_str().is_none_or(str::is_empty))
        || ["params", "unread"]
            .iter()
            .any(|&field| data.get(field).is_some_and(|v| !v.is_object()))
    {
        add(key.refused("invalid"));
        return;
    }
    key.launch = Some(crate::proof::sha256(&serde_json::to_vec(&methods).unwrap()));
    let empty = Map::new();
    let params = data["params"].as_object().unwrap_or(&empty);
    let unread = data["unread"].as_object().unwrap_or(&empty);
    if params.is_empty() && unread.is_empty() {
        add(key.refused("unavailable"));
        return;
    }
    for (entity, param) in params {
        let mut k = key.clone();
        k.entity = Some(entity.clone());
        let fp = param["fp"]
            .as_array()
            .filter(|v| matches!(v.len(), 2 | 3) && v.iter().all(number));
        let shape = param["shape"]
            .as_array()
            .filter(|v| v.iter().all(|n| n.as_i64().is_some_and(|x| x >= 0)));
        let dtype = param["dtype"].as_str().and_then(structured::label);
        if let (Some(fp), Some(shape), Some(dtype)) = (fp, shape, dtype) {
            k.semantics=json!({"group":group,"launch_state":launch_state,"shape":[fp.len()],"parameter_shape":shape,"dtype":dtype}).to_string();
            add(k);
        } else {
            add(k.refused("invalid"));
        }
    }
    for entity in unread.keys() {
        let mut k = key.clone();
        k.entity = Some(entity.clone());
        add(k.refused("refused"));
    }
}

fn frozen(mut key: Key, data: &Value) -> Key {
    key.version = data["v"].as_i64();
    key.kind = "summary";
    if key.version != Some(1) {
        return key.refused("unsupported_version");
    }
    if ["watched", "compared", "baselined", "refused_count", "every", "samples"]
        .iter()
        .any(|&field| data.get(field).is_some_and(|v| !v.is_u64()))
        || data.get("refused").is_some_and(|v| !v.is_object())
    {
        return key.refused("invalid");
    }
    let shown = data["refused"].as_object().map_or(0, |v| v.len() as u64);
    let refused = data["refused_count"].as_u64().unwrap_or(0).max(shown);
    if data.get("unavailable").is_some() {
        key.semantics = json!({"refused_count":refused}).to_string();
        return key.refused("unavailable");
    }
    if !data["watched"].is_u64() {
        return key.refused("invalid");
    }
    key.semantics = json!({"watched":data["watched"],"compared":data["compared"],"baselined":data["baselined"],
        "refused_count":refused,"samples":data["samples"],"cadence":data["every"]})
    .to_string();
    if refused > 0 {
        key.reason = Some("partial");
    }
    key
}

fn probe(row: &Value, scope: Scope, add: &mut impl FnMut(Key)) {
    let key = |family, name: &str| {
        let mut k = Key::new(scope, family, name);
        k.version = row["record_version"].as_i64();
        k
    };
    if let Some(probe) = row.get("probe") {
        for (field, reason) in [
            ("attention_restore_failed", "failed"),
            ("attention_reader_failed", "failed"),
            ("attention_not_read", "refused"),
        ] {
            if let Some(entities) = probe[field].as_object() {
                for entity in entities.keys() {
                    let mut k = key("probe", field);
                    k.entity = Some(entity.clone());
                    k.kind = "summary";
                    add(k.refused(reason));
                }
            }
        }
        let mut k = key("probe", "probe");
        k.kind = "summary";
        if probe.get("error").is_some() {
            add(k.refused("failed"));
            return;
        }
        if probe.get("not_run").is_some() {
            add(k.refused("not_run"));
            return;
        }
        if !probe.is_object() {
            add(k.refused("invalid"));
            return;
        }
        add(k);
    }
    if let Some(attention) = row["probe"]["attention"].as_object() {
        for (entity, head) in attention {
            let mut descriptor = |name: &str, kind, shape: Option<Value>| {
                let mut k = key("probe", name);
                k.kind = kind;
                k.entity = Some(entity.clone());
                if let Some(shape) = shape {
                    k.semantics = json!({"shape":shape}).to_string();
                } else {
                    k = k.refused("invalid");
                }
                add(k);
            };
            if let Some(grid) = row["probe_maps"].get(entity).or_else(|| head.get("map")) {
                let shape = grid.as_array().and_then(|rows| {
                    let n = rows.first()?.as_array()?.len();
                    (n > 0
                        && rows
                            .iter()
                            .all(|r| r.as_array().is_some_and(|v| v.len() == n && v.iter().all(number))))
                    .then(|| json!([rows.len(), n]))
                });
                descriptor("map", "matrix", shape);
            }
            for stat in ["entropy_share", "max_logit"] {
                if let Some(values) = head.get(stat) {
                    let shape = values
                        .as_array()
                        .filter(|v| !v.is_empty() && v.iter().all(number))
                        .map(|v| json!([v.len()]));
                    descriptor(stat, "vector", shape);
                }
            }
        }
    }
    if let Some(histograms) = row["probe"]
        .get("histograms")
        .or_else(|| row.get("probe_histograms"))
        .and_then(Value::as_object)
    {
        for (entity, histogram) in histograms {
            let mut k = key("probe", "histogram");
            k.kind = "distribution";
            k.entity = Some(entity.clone());
            if let Some(counts) = histogram["counts"]
                .as_array()
                .filter(|v| !v.is_empty() && v.iter().all(Value::is_u64))
            {
                k.semantics = json!({"shape":[counts.len()]}).to_string();
            } else {
                k = k.refused("invalid");
            }
            add(k);
        }
    }
}

fn clips(data: &Value, row: &Value, scope: Scope, pos: Position, mut add: impl FnMut(Key, Position)) {
    let mut key = Key::new(scope, "clipping", "calls");
    key.version = data["version"].as_i64();
    key.kind = "calls";
    if key.version != Some(1) {
        add(key.refused("unsupported_version"), pos);
        return;
    }
    let Some(calls) = data["calls"].as_array().filter(|a| a.len() <= 32) else {
        add(key.refused("invalid"), pos);
        return;
    };
    let mut incomplete = ["compiled", "buffer", "unobserved"]
        .into_iter()
        .find(|s| data["incomplete"] == *s);
    let omitted = data["omitted"].as_u64().filter(|n| *n <= i64::MAX as u64);
    let mut last = 0;
    if omitted.is_none() && (data.get("omitted").is_some() || incomplete.is_none())
        || data.get("incomplete").is_some() && incomplete.is_none()
        || !calls.iter().enumerate().all(|(i, call)| {
            let Some(n) = call["ordinal"].as_u64() else {
                return false;
            };
            let valid = n > last && n <= i64::MAX as u64 && omitted.is_none_or(|m| n <= m + i as u64 + 1);
            last = n;
            valid
        })
    {
        add(key.refused("invalid"), pos);
        return;
    }
    if omitted == Some(0)
        && incomplete.is_none()
        && (row["clip_calls"].as_u64().is_some_and(|n| n > calls.len() as u64)
            || calls.is_empty() && !row["clip_grad_norm"].is_null())
    {
        incomplete = Some("invalid");
    }
    for call in calls {
        let mut k = key.clone();
        k.reason = incomplete.or_else(|| omitted.filter(|m| *m > 0).map(|_| "omitted"));
        let mut properties = json!({"cadence":"call"});
        if omitted.is_none() {
            properties["omitted"] = Value::Null;
        }
        for field in ["scope", "algorithm", "dtype", "source_version"] {
            if let Some(text) = call[field].as_str().filter(|s| super::clip_property(s)) {
                properties[field] = json!(text);
            }
        }
        for field in ["optimizer", "group"] {
            if let Some(index) = call[field].as_u64() {
                properties[field] = json!(index);
            }
        }
        if let Some(parameters) = call["parameters"]
            .as_array()
            .filter(|v| v.len() <= 64 && v.iter().all(Value::is_u64))
        {
            properties["parameters"] = json!(parameters);
        }
        if let Some(source) = call["source"].as_str() {
            k.source = source.into();
        }
        k.semantics = properties.to_string();
        add(
            k,
            Position {
                ordinal: call["ordinal"].as_u64(),
                ..pos
            },
        );
    }
    if let Some(reason) = incomplete {
        let mut gap = key.refused(reason);
        if omitted.is_none() {
            gap.semantics = json!({"omitted":null}).to_string();
        }
        add(
            gap,
            Position {
                omitted: omitted.unwrap_or(0),
                ..pos
            },
        );
    } else if let Some(omitted) = omitted.filter(|n| *n > 0) {
        add(key.refused("omitted"), Position { omitted, ..pos });
    }
}
