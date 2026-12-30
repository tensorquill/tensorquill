//! Dated training facts independent of optimizer flags. Only typed quantities,
//! batch digests and closed vocabularies cross this projection, never example references.
use aws_lc_rs::hmac;
use serde_json::{json, Value};

fn counts(input: &Value, keys: &str) -> Value {
    let mut result = json!({});
    for name in keys.split_ascii_whitespace() {
        if let Some(n) = input[name].as_u64().filter(|n| i64::try_from(*n).is_ok()) {
            result[name] = json!(n);
        }
    }
    result
}

fn choice(input: &Value, out: &mut Value, name: &str, choices: &str) {
    if let Some(word) = input[name]
        .as_str()
        .filter(|s| choices.split_ascii_whitespace().any(|x| x == *s))
    {
        out[name] = json!(word);
    }
}

fn list(input: &Value, meta: &mut Value, project: impl Fn(&Value) -> Value) -> Value {
    match input.as_array() {
        Some(rows) if rows.len() <= 256 => Value::Array(rows.iter().map(project).collect()),
        _ => {
            meta["projection_omitted"] = json!(true);
            Value::Null
        }
    }
}

fn reasons(check: &str, entry: &Value) -> Option<Value> {
    let vocabulary = match check {
        "position" => "packed_layout_missing packed_layout_untrusted packed_layout_invalid packed_policy_unknown packed_positions_missing packed_positions_invalid packed_capture_unavailable",
        "first_token" => "packed_layout_missing packed_layout_untrusted packed_layout_invalid packed_targets_missing packed_targets_invalid packed_target_conflict packed_capture_unavailable",
        _ => "packed_targets_missing packed_targets_invalid packed_target_conflict packed_padding_unknown packed_attention_invalid packed_padding_conflict packed_capture_unavailable",
    };
    if entry.as_object()?.len() != 3 {
        return None;
    }
    let mut choices = vocabulary.split_ascii_whitespace();
    for word in entry["reasons"].as_array()? {
        let code = word.as_str()?;
        choices.find(|s| *s == code)?;
    }
    Some(entry["reasons"].clone())
}

fn packed(note: &Value) -> Value {
    let mut out = counts(note, "mb train_mb");
    choice(note, &mut out, "source", "lengths offsets both");
    choice(note, &mut out, "position_policy", "reset continuous");
    choice(note, &mut out, "padding_side", "left right none");
    choice(note, &mut out, "alignment", "caller model");
    for check in ["position", "first_token", "padding"] {
        out[check] = counts(&note[check], "checked violations");
        out[check]["reasons"] = json!(reasons(check, &note[check]));
    }
    out
}

fn data(block: &Value, meta: &mut Value) -> Value {
    let mut out = counts(block, "epoch sampler_epoch batches train_batches batches_counted uncounted_batches input_tokens pad_tokens non_pad_tokens loss_tokens min_loss_tokens max_loss_tokens zero_loss_batches padding_only_batches microbatches_truncated");
    if let Some(hash) = block["batch_hash"].as_str() {
        let digits = hash
            .strip_prefix("v2:")
            .or_else(|| hash.strip_prefix("v3:"))
            .unwrap_or(hash);
        if digits.len() == 16 && digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            out["batch_hash"] = json!(hash);
        }
    }
    if let Some(v) = block["coverage_complete"].as_bool() {
        out["coverage_complete"] = json!(v);
    }
    let conventions = "loss_mask shift_labels causal_lm_shifted unshifted explicit mixed";
    choice(block, &mut out, "label_convention", conventions);
    for key in ["loss_frac", "counted_loss_frac", "min_loss_frac", "max_loss_frac"] {
        if block[key].is_number() {
            out[key] = block[key].clone();
        }
    }
    if let Some(rows) = block.get("microbatches") {
        out["microbatches"] = list(rows, meta, |row| {
            let mut entry = counts(row, "mb input_tokens pad_tokens non_pad_tokens loss_tokens");
            choice(row, &mut entry, "convention", conventions);
            entry
        });
    }
    if let Some(notes) = block.get("packed") {
        out["packed"] = list(notes, meta, packed);
    }
    if let Some(r) = block.get("reply_endings") {
        let mut replies = counts(r, "replies eligible supervised masked excluded empty_batch truncated missing pad_only unknown rows_without_reply counted unread first_masked_mb");
        choice(r, &mut replies, "policy", "require observe");
        choice(r, &mut replies, "shift", "caller model");
        choice(r, &mut replies, "boundary", "reply_mask reply_start sequence_end");
        if let Some(mbs) = r.get("masked_mbs") {
            replies["masked_mbs"] = list(mbs, meta, |v| json!(v.as_u64()));
        }
        out["reply_endings"] = replies;
    }
    out
}

pub(super) fn boundary(row: &Value, meta: &mut Value, signing: &hmac::Key) -> Value {
    let mut out = counts(row, "microbatches microbatches_noted");
    if row.get("phase").is_some() {
        out["phase"] = Value::Null;
        choice(row, &mut out, "phase", "train eval");
    }
    if row.get("microbatches_noted").is_some() && out.get("microbatches_noted").is_none() {
        out["microbatches_noted"] = Value::Null;
    }
    if let Some(block) = row.get("data") {
        out["data"] = data(block, meta);
    }
    if let Some(note) = row.get("batch_plan") {
        let mut header = counts(note, "v completed world_size");
        let plan = &note["plan"];
        let mut values = counts(plan, "microbatches rows examples updates");
        choice(plan, &mut values, "tail", "carry drop flush");
        choice(plan, &mut values, "scope", "rank job");
        header["plan"] = values;
        out["batch_plan"] = header;
    }
    if let Some(note) = row.get("batch_units") {
        out["batch_units"] = json!({"groups":list(&note["groups"], meta, |group| {
            let mut units = counts(group, "n rows examples indices");
            if let Some(end) = group["end"].as_bool() {
                units["end"] = json!(end);
            }
            units
        })});
        match super::records::training_units(row) {
            Some((plan, Some(launch))) => {
                let payload = serde_json::to_vec(&("training.launch", plan, launch)).unwrap();
                let tag = hmac::sign(signing, &payload);
                out["batch_units"]["launch_ref"] = json!(hex::encode(tag.as_ref()));
            }
            Some((_, None)) => {}
            None => out["batch_units"]["invalid"] = json!(true),
        }
    }
    if let Some(note) = row.get("loss_weighting") {
        let mut objective = counts(note, "world_size");
        choice(note, &mut objective, "objective", "token_mean microbatch_mean");
        choice(note, &mut objective, "precision", "float32 float64");
        choice(note, &mut objective, "rank_reduction", "local ddp_mean global");
        choice(note, &mut objective, "state", "not_checked");
        if let Some(terms) = note.get("terms") {
            objective["terms"] = list(terms, meta, |term| {
                let mut fields = counts(term, "target_count");
                if super::super::structured::number(&term["loss_sum"]) {
                    fields["loss_sum"] = term["loss_sum"].clone();
                }
                fields
            });
        }
        out["loss_weighting"] = objective;
    }
    out
}

/// JSON.parse loses the distinction between 2.0 and the integer 2. Keep the
/// generic call intact but flag values the typed training reader must refuse.
pub(super) fn invalid(entry: &Value) -> bool {
    entry.as_object().is_none_or(|m| m.len() != 5)
        || entry["value"].as_array().is_none_or(|rows| {
            rows.iter().any(|row| {
                row.as_object().is_none_or(|fields| {
                    fields
                        .iter()
                        .any(|(name, v)| v.is_f64() && !matches!(name.as_str(), "weight" | "uncertainty"))
                })
            })
        })
}
