//! Project one catalog identity out of the committed parts of its discovery generation.
use super::{changed, inventory, records, Key, Position, Query, ReadError, Run, StoreReader};
pub(super) mod calculations;
mod envelope;
mod extract;
mod snapshot;
mod training;
pub(super) use extract::precise;
use serde::Serialize;
use serde_json::{json, Value};

fn invalid() -> ReadError {
    ReadError::bad_parameter("measurements", "invalid measurement selector or range")
}

#[derive(Clone, Copy, Serialize)]
struct Selection<'a> {
    run: &'a str,
    id: &'a str,
    generation: &'a str,
    rank: i32,
    attempt: Option<i64>,
    mode: &'a str,
    buckets: i128,
    limit: usize,
    latest: bool,
    derived: bool,
    field: Option<&'a str>,
    index: Option<usize>,
    ordinal: Option<u64>,
    seq: Option<i64>,
    open_from: bool,
    open_to: bool,
    from: i128,
    to: i128,
}

impl<'a> Selection<'a> {
    fn parse(q: &'a Query, run: &'a str) -> Result<Self, ReadError> {
        q.only(&[
            "id",
            "generation",
            "rank",
            "mode",
            "step",
            "attempt",
            "resolution",
            "seq",
            "field",
            "index",
            "ordinal",
            "from_step",
            "to_step",
            "limit",
            "page_token",
            "fragments",
            "fragment_token",
            "buckets",
            "derived",
        ])
        .map_err(|_| invalid())?;
        let token = |name, n| {
            q.get(name)
                .filter(|s| s.len() == n && s.bytes().all(|c| c.is_ascii_hexdigit()))
                .ok_or_else(invalid)
        };
        let id = token("id", 64)?;
        let generation = token("generation", 32)?;
        let rank = super::super::parse_rank(q.get("rank").ok_or_else(invalid)?).map_err(|_| invalid())?;
        let mode = q.get("mode").ok_or_else(invalid)?;
        let (from, to) = match mode {
            "point" if q.get("from_step").is_none() && q.get("to_step").is_none() && q.get("limit").is_none() => {
                let n = i128::from(
                    q.int("step", None, i64::MIN, i64::MAX)
                        .map_err(|_| invalid())?
                        .ok_or_else(invalid)?,
                );
                (n, n + 1)
            }
            "rows" | "overview" | "tile" if q.get("step").is_none() => {
                let (a, b) = q.steps().map_err(|_| invalid())?;
                (
                    i128::from(a.unwrap_or(i64::MIN)),
                    b.map(i128::from).unwrap_or(i128::from(i64::MAX) + 1),
                )
            }
            _ => return Err(invalid()),
        };
        if (mode != "overview" && q.get("buckets").is_some()) || (mode == "overview" && q.get("limit").is_some()) {
            return Err(invalid());
        }
        let buckets = i128::from(q.int("buckets", Some(1024), 1, 1024).map_err(|_| invalid())?.unwrap());
        let limit = q.int("limit", Some(256), 1, 256).map_err(|_| invalid())?.unwrap() as usize;
        let attempt = q.int("attempt", None, i64::MIN, i64::MAX).map_err(|_| invalid())?;
        let seq = q.int("seq", None, 0, i64::MAX).map_err(|_| invalid())?;
        let field = q.get("field");
        let index = q
            .int("index", None, 0, i64::MAX)
            .map_err(|_| invalid())?
            .map(|n| n as usize);
        let ordinal = q
            .int("ordinal", None, 0, i64::MAX)
            .map_err(|_| invalid())?
            .map(|n| n as u64);
        if field.is_some_and(|f| super::structured::label(f).is_none() || index.is_some()) {
            return Err(invalid());
        }
        let latest = match q.get("resolution") {
            None | Some("exact") => false,
            Some("latest_scalar")
                if mode == "point" && seq.is_none() && ordinal.is_none() && field.is_none() && index.is_none() =>
            {
                true
            }
            _ => return Err(invalid()),
        };
        Ok(Self {
            run,
            id,
            generation,
            rank,
            attempt,
            mode,
            buckets,
            limit,
            derived: match q.get("derived") {
                None => false,
                Some("true") if matches!(mode, "point" | "rows") && field.is_none() && index.is_none() => true,
                _ => return Err(invalid()),
            },
            latest,
            field,
            index,
            ordinal,
            seq,
            open_from: q.get("from_step").is_none(),
            open_to: q.get("to_step").is_none(),
            from,
            to,
        })
    }

    fn validate(&self, key: &Key) -> Result<(), ReadError> {
        let scope = key.scope.ok_or_else(invalid)?;
        if scope.rank != self.rank || self.attempt.is_some_and(|a| a != scope.attempt) {
            return Err(invalid());
        }
        if matches!(
            (key.family, key.name.as_str()),
            ("training", "boundary") | ("system", "device_snapshot") | ("router", "moe_source") | ("diagnostic", _)
        ) && (!matches!(self.mode, "point" | "rows") || self.field.is_some())
        {
            return Err(invalid());
        }
        if self.latest && (key.family != "scalar" || key.status != "available") {
            return Err(invalid());
        }
        if self.index.is_some() && !matches!(key.kind, "matrix" | "vector")
            || self.field.is_some()
                && !(matches!(key.kind, "summary" | "distribution")
                    || key.family == "clipping"
                    || key.family == "measurement" && matches!(key.kind, "sample" | "span" | "event"))
        {
            return Err(invalid());
        }
        Ok(())
    }

    fn eligible(&self, key: &Key, part: &inventory::Part) -> bool {
        self.from < self.to
            && part.scope.rank == self.rank
            && (self.latest || Some(part.scope) == key.scope && part.scalar == (key.attachment == Some("scalar")))
            && self.attempt.is_none_or(|a| a == part.scope.attempt)
            && (self.attempt.is_some() || part.cut.is_none_or(|cut| self.from < i128::from(cut)))
            && if part.scalar {
                self.seq.is_none_or(|seq| (part.first..=part.last).contains(&seq))
            } else {
                self.seq.is_none()
                    && i128::from(part.first) < self.to
                    && i128::from(part.last) >= self.from
                    && (self.attempt.is_some() || part.cut.is_none_or(|c| part.first < c))
            }
    }

    fn competing_column(&self, key: &Key, k: &Key) -> bool {
        self.mode == "point"
            && key.status == "available"
            && (k.family == "column"
                && k.name == "extra_json"
                && matches!(key.family, "scalar" | "measurement" | "clipping" | "backward")
                || key.family == "scalar"
                    && k.family == "scalar"
                    && k.name == key.name
                    && k.status == "unreadable"
                    && k.semantics == key.semantics)
    }

    fn includes(&self, p: Position) -> bool {
        (self.from..self.to).contains(&i128::from(p.step)) && self.seq.is_none_or(|seq| p.seq == Some(seq))
    }

    fn matches(&self, key: &Key, candidate: &Key) -> bool {
        if !self.latest {
            return key == candidate;
        }
        candidate
            .scope
            .is_some_and(|s| s.rank == self.rank && self.attempt.is_none_or(|a| s.attempt == a))
            && candidate.family == key.family
            && candidate.name == key.name
            && candidate.entity == key.entity
            && candidate.source == key.source
            && candidate.semantics == key.semantics
            && candidate.status == "available"
    }
}

fn extent(from: i128, to: i128) -> Value {
    json!({"from_step":from.to_string(),"to_step":to.to_string()})
}

const BODY: usize = 2 * 1024 * 1024;

#[derive(Default, Clone, Copy, serde::Deserialize, Serialize)]
struct Cursor {
    part: usize,
    row: usize,
    entry: usize,
    serial: u64,
    expert: usize,
    offset: usize,
}

impl Cursor {
    fn token(self, run: &Run, q: &Selection) -> String {
        let bytes = serde_json::to_vec(&(q, self)).unwrap();
        let tag = super::hmac::sign(&run.signing, &bytes);
        format!(
            "{}{}",
            hex::encode(serde_json::to_vec(&self).unwrap()),
            hex::encode(tag.as_ref())
        )
    }

    fn start(token: Option<&str>, run: &Run, q: &Selection) -> Result<Self, ReadError> {
        let Some(token) = token else {
            return Ok(Self::default());
        };
        if !(66..=512).contains(&token.len()) || !token.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err(invalid());
        }
        let data = hex::decode(&token[..token.len() - 64]).map_err(|_| changed())?;
        let cursor: Self = serde_json::from_slice(&data).map_err(|_| changed())?;
        if cursor.token(run, q) != token {
            return Err(changed());
        }
        Ok(cursor)
    }

    /// The projection is already privacy-filtered JSON. Its only remaining
    /// escapes in a string are quotes and backslashes, at most two bytes per byte.
    fn fragment(self, run: &Run, q: &Selection, text: &str, space: usize) -> Option<Value> {
        let at = Self { offset: 0, ..self };
        let scope = serde_json::to_vec(&("fragment", q, at, crate::proof::sha256(text.as_bytes()))).unwrap();
        let identity = hex::encode(super::hmac::sign(&run.signing, &scope).as_ref());
        let mut end = text.len().min(self.offset + space / 2);
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        let slice = text.get(self.offset..end).filter(|s| !s.is_empty())?;
        let next = (end < text.len()).then(|| {
            let cursor = Self { offset: end, ..at };
            format!("{identity}{}", cursor.token(run, q))
        });
        Some(json!({"identity":identity,"offset":self.offset,"total":text.len(),"text":slice,"next_token":next}))
    }
}

#[derive(Default)]
struct Page {
    items: Vec<Box<serde_json::value::RawValue>>,
    used: usize,
    actual: Option<(i128, i128)>,
    status: Option<String>,
    omitted: Option<u64>,
    redacted: usize,
    support_gap: Option<Value>,
    fragment: Option<Value>,
}

impl Page {
    fn observe(&mut self, item: &Value, pos: Position, at: Cursor) {
        let omitted = item
            .get("omitted")
            .map_or(Some(0), |v| v.as_u64().or_else(|| v.as_str()?.parse().ok()));
        let measured = item["status"] == "available";
        self.redacted +=
            usize::from(item["projection_omitted"] == true || (!measured && item["status"] != "no_sample"));
        if at.entry == 0 && at.expert == 0 {
            self.omitted = super::sum_omissions(self.omitted, omitted);
        }
        if measured || matches!(self.status.as_deref(), None | Some("no_sample")) {
            self.status = item["status"].as_str().map(str::to_owned);
        }
        if !measured {
            if self.support_gap.is_none() {
                let mut gap = pos.json();
                for field in ["attempt", "ordinal", "status", "reason", "displaced"] {
                    if let Some(v) = item.get(field) {
                        gap[field] = v.clone();
                    }
                }
                self.support_gap = Some(gap);
            }
            return;
        }
        let n = i128::from(pos.step);
        let (lo, hi) = self.actual.get_or_insert((n, n + 1));
        *lo = (*lo).min(n);
        *hi = (*hi).max(n + 1);
    }

    fn add(&mut self, mut item: Value, pos: Position, at: Cursor, space: usize, run: &Run, q: &Selection) -> bool {
        extract::precise(&mut item);
        let mut text = serde_json::value::to_raw_value(&item).unwrap();
        if text.get().len() + 1 > space {
            if run.fragments {
                if !self.items.is_empty() {
                    return false;
                }
                self.fragment = at.fragment(run, q, text.get(), space);
                self.observe(&item, pos, at);
                return true;
            }
            item = json!({"step":item["step"],"seq":item["seq"],"ordinal":item["ordinal"],"attempt":item["attempt"],
                "status":"omitted","reason":"byte_limit","projection_omitted":true,"omitted":item["omitted"]});
            text = serde_json::value::to_raw_value(&item).unwrap();
        }
        if self.used + text.get().len() + 1 > space {
            return false;
        }
        self.used += text.get().len() + 1;
        self.items.push(text);
        self.observe(&item, pos, at);
        true
    }

    fn finish(self, mut reply: Value, token: Option<String>) -> Result<String, ReadError> {
        reply["actual"] = self.actual.map_or(Value::Null, |(a, b)| extent(a, b));
        reply["status"] = json!(self.status.as_deref().unwrap_or(if token.is_some() {
            "scanning"
        } else if reply["complete"] == true {
            "no_sample"
        } else {
            "unavailable"
        }));
        reply["next_page_token"] = json!(token);
        if let Some(fragment) = self.fragment {
            reply["fragment"] = fragment;
        }
        reply["omitted"] = json!(self.omitted);
        reply["projection_omitted"] = json!(self.redacted);
        if reply["mode"] == "overview" {
            reply["support_gap"] = json!(self.support_gap);
        }
        reply["complete"] = json!(
            matches!(self.status.as_deref(), None | Some("available" | "no_sample"))
                && reply["complete"] == true
                && reply["next_page_token"].is_null()
                && self.redacted == 0
                && self.omitted == Some(0)
        );
        extract::precise(&mut reply);
        #[derive(Serialize)]
        struct Reply {
            #[serde(flatten)]
            header: Value,
            items: Vec<Box<serde_json::value::RawValue>>,
        }
        let text = serde_json::to_string(&Reply {
            header: reply,
            items: self.items,
        })
        .map_err(ReadError::internal)?;
        if text.len() > BODY {
            return Err(ReadError::too_large("measurement response", text.len() as u64, BODY));
        }
        Ok(text)
    }
}

fn header(run: &Run, q: &Selection, key: &Key) -> Value {
    let views = &run.sorted[key];
    let mut descriptor = key.item(
        &run.name,
        if q.attempt.is_some() {
            &views.all
        } else {
            &views.resolved
        },
    );
    let complete = run.gaps.is_empty() && key.reason.is_none();
    descriptor["complete"] = json!(complete);
    json!({"id":q.id,"rank":q.rank,"generation":run.generation,"descriptor":descriptor,
        "mode":q.mode,"resolution":if q.latest{"latest_scalar"}else{"exact"},"history":if q.attempt.is_some(){"historical"}else{"resolved"},
        "requested":extent(q.from,q.to),"complete":complete,"missing_ranges":run.gaps,
        "missing_omitted":run.missing.saturating_sub(run.gaps.len()),"thinned":false})
}

#[derive(Default)]
struct Accumulator {
    page: Page,
    best: Option<(bool, usize, Option<i64>)>,
    winner: Option<String>,
    uncertain: Option<(bool, usize, Option<i64>)>,
    ambiguous: bool,
    envelope: envelope::Envelope,
}

impl Accumulator {
    fn gap(&mut self, part: &inventory::Part, seq: Option<i64>) {
        self.uncertain = self.uncertain.max(Some((part.scalar, part.order, seq)));
    }

    /// Match the ordinary scalar series. Only an explicit merge may displace an earlier candidate.
    fn candidate(&mut self, part: &inventory::Part, p: Position, key: &Key, q: &Selection, capture: bool) -> bool {
        let priority = (part.scalar, part.order, p.seq);
        if self.best.is_some_and(|previous| previous > priority) {
            return false;
        }
        // In a raw capture the final attachment wins a tie, as in merged_scalar_points.
        if self.best != Some(priority) || capture {
            self.best = Some(priority);
            self.winner = Some(key.id(q.run));
            self.page = Page {
                omitted: Some(0),
                ..Page::default()
            };
            self.ambiguous = false;
        }
        true
    }
}

/// Ordinals include every training row of this attempt, even outside the query.
/// The index retains a boundary sample for each row. A broken part ends the proven prefix.
fn training_offsets(run: &Run, key: &Key) -> Vec<Option<u64>> {
    let mut parts: Vec<_> = run
        .parts
        .iter()
        .enumerate()
        .filter(|(_, (_, (part, _)))| !part.scalar && Some(part.scope) == key.scope)
        .collect();
    if run.inventory.capture.is_empty() {
        parts.sort_by_key(|(_, (_, (part, _)))| part.first);
    }
    let mut offsets = vec![None; run.parts.len()];
    let mut start = 0;
    for (i, (_, (_, saved))) in parts {
        let Ok((groups, _, _)) = saved else { break };
        let rows: u64 = groups
            .iter()
            .map(|((all, _), fields)| {
                let boundaries = fields
                    .iter()
                    .filter(|k| k.family == "training" && k.name == "boundary")
                    .count();
                all.count * boundaries as u64
            })
            .sum();
        if rows == 0 {
            break;
        }
        offsets[i] = Some(start);
        start += rows;
    }
    offsets
}

/// Rows and tiles resume from the signed cursor alone. A whole-query result
/// retains its single winning point or compact buckets until the final part.
#[derive(Default)]
pub(super) struct Pending {
    calculations: calculations::Pending,
    scans: std::collections::VecDeque<(String, Accumulator)>,
    serial: u64,
}

pub(super) async fn read(
    reader: Option<&StoreReader>,
    run: &Run,
    query: &Query,
    pending: &mut Pending,
    cancel: &tokio::sync::watch::Sender<()>,
) -> Result<String, ReadError> {
    if query.get("calculation").is_some() {
        return calculations::read(reader, run, query, &mut pending.calculations, cancel).await;
    }
    let request = Selection::parse(query, &run.name)?;
    let mut q = request;

    let fragment = query
        .get("fragment_token")
        .map(|token| {
            if !run.fragments
                || !matches!(q.mode, "point" | "rows")
                || query.get("page_token").is_some()
                || token.len() > 512
            {
                return Err(invalid());
            }
            token.split_at_checked(64).ok_or_else(invalid)
        })
        .transpose()?;
    let start = Cursor::start(
        fragment.map(|(_, token)| token).or_else(|| query.get("page_token")),
        run,
        &q,
    )?;
    if fragment.is_some() != (start.offset > 0) {
        return Err(changed());
    }
    if run.scanning()
        || q.generation != run.generation
        || inventory::listing(reader, &run.name).await? != run.inventory.listing
    {
        return Err(changed());
    }
    let (key, _) = run
        .sorted
        .iter()
        .find(|(k, _)| k.id(&run.name) == q.id)
        .ok_or_else(changed)?;
    q.validate(key)?;
    if run.fragments && q.mode == "overview" && key.family == "training" && key.name == "weights_unchanged" {
        return Err(invalid());
    }
    let mut reply = header(run, &q, key);
    let mut more_experts = None;
    let mut band = 0..0;
    if q.mode == "tile" {
        if key.status != "available" || q.index.is_some() || q.field.is_some() {
            return Err(invalid());
        }
        let descriptor = &reply["descriptor"];
        let width = match (key.family, key.kind) {
            ("measurement" | "router", "vector") if descriptor["axes"] == json!(["expert"]) => 1,
            ("measurement", "matrix")
                if key.source == "routing"
                    && descriptor["population"] == "assignments"
                    && descriptor["axes"] == json!(["expert", "field"]) =>
            {
                descriptor["shape"][1].as_u64().ok_or_else(invalid)? as usize
            }
            _ => return Err(invalid()),
        };
        let experts = descriptor["shape"][0].as_u64().ok_or_else(invalid)? as usize;
        band = start.expert..(start.expert + 128).min(experts);
        reply["total_experts"] = json!(experts);
        reply["expert_from"] = json!(band.start);
        reply["expert_to"] = json!(band.end);
        if band.end < experts {
            more_experts = Some(Cursor {
                expert: band.end,
                ..Cursor::default()
            });
        }
        band = band.start * width..band.end * width;
    }
    extract::precise(&mut reply);
    let overhead = reply.to_string().len() + 2048;
    if overhead + 512 >= BODY {
        return Err(ReadError::too_large("measurement descriptor", overhead as u64, BODY));
    }
    let aggregate = matches!(q.mode, "overview" | "point");
    if q.mode == "overview" {
        reply["requested_buckets"] = json!(q.buckets);
        let views = &run.sorted[key];
        let samples = if q.attempt.is_some() {
            &views.all
        } else {
            &views.resolved
        };
        if let Some(p) = samples.first.filter(|_| q.open_from) {
            q.from = i128::from(p.step);
        }
        if let Some(p) = samples.last.filter(|_| q.open_to) {
            q.to = i128::from(p.step) + 1;
        }
    }
    let mut result = if let Some(token) = query.get("page_token").filter(|_| aggregate) {
        let ix = pending.scans.iter().position(|(t, _)| t == token).ok_or_else(changed)?;
        pending.scans.remove(ix).unwrap().1
    } else {
        Accumulator {
            page: Page {
                omitted: Some(0),
                ..Page::default()
            },
            ..Accumulator::default()
        }
    };
    let mut bytes = 0;
    let mut n = 0;
    let mut next = None;
    let offsets = (key.family == "training" && key.name == "checkpoint").then(|| training_offsets(run, key));

    for (i, (path, (_, saved))) in run.parts.iter().enumerate().skip(start.part) {
        // Reused summaries can predate a cutoff that left a whole part on one side.
        let part = &run.inventory.parts[path];
        if !q.eligible(key, part) {
            continue;
        }
        let Ok((groups, _, _)) = saved else {
            if q.mode == "point" {
                result.gap(part, part.scalar.then_some(part.last));
            }
            continue;
        };
        if !groups.iter().any(|((samples, _), keys)| {
            samples.last.is_some_and(|p| i128::from(p.step) >= q.from)
                && samples.first.is_some_and(|p| {
                    i128::from(p.step) < q.to && (q.attempt.is_some() || part.cut.is_none_or(|cut| p.step < cut))
                })
                && keys.iter().any(|k| q.matches(key, k) || q.competing_column(key, k))
        }) {
            continue;
        }
        bytes += part.size;
        n += 1;
        if n > super::super::PARTS_AT_ONCE || bytes > super::index::MAX_PART_BYTES {
            next = Some(Cursor {
                part: i,
                expert: start.expert,
                ..Cursor::default()
            });
            break;
        }
        if cancel.is_closed() {
            return Err(changed());
        }
        let body = run.inventory.body(reader, path, part.size).await?;
        let skip = if i == start.part { start.row } else { 0 };
        let mut at = Cursor {
            part: i,
            row: skip,
            expert: start.expert,
            ..Cursor::default()
        };
        records::scan(
            body,
            run,
            part,
            Some((key, skip)),
            |p| {
                if cancel.is_closed() {
                    return Err("canceled");
                }
                Ok(q.includes(p) && (q.attempt.is_some() || part.cut.is_none_or(|c| p.step < c)))
            },
            |mut k: Key, p, row, idx| {
                k.attachment = Some(if p.seq.is_some() { "scalar" } else { "training" });
                if q.competing_column(key, &k) {
                    result.gap(part, p.seq);
                }
                if !q.matches(key, &k) || q.ordinal.is_some_and(|o| p.ordinal != Some(o)) {
                    return Ok(true);
                }
                if idx != at.row {
                    at.row = idx;
                    at.entry = 0;
                }
                if i == start.part && idx == start.row && at.entry < start.entry {
                    at.entry += 1;
                    return Ok(true);
                }
                if q.latest && !result.candidate(part, p, &k, &q, reader.is_none()) {
                    return Ok(true);
                }
                if q.mode == "point" && (!result.page.items.is_empty() || result.page.fragment.is_some()) {
                    result.ambiguous = true;
                    return Ok(q.latest);
                }
                if !aggregate && (result.page.items.len() == q.limit || result.page.fragment.is_some()) {
                    next = Some(at);
                    return Ok(false);
                }
                let mut item = extract::item(&k, p, row, &q, run);
                if q.derived {
                    if let Some(value) = calculations::annotation(&k, &item, run) {
                        item["derived"] = value;
                    }
                }
                item["displaced"] = json!(part.cut.is_some_and(|c| p.step >= c));
                if let Some(offsets) = &offsets {
                    item["training_index"] = json!(offsets[i].map(|first| (first + idx as u64).to_string()));
                }
                if q.mode == "tile" {
                    for field in ["value", "mask"] {
                        if let Some(values) = item.get_mut(field).and_then(Value::as_array_mut) {
                            *values = values.get(band.clone()).ok_or("unreadable")?.to_vec();
                        }
                    }
                }
                if q.mode == "overview" {
                    if item["status"] == "available" && !result.envelope.add(&item, p, &q) {
                        item["status"] = json!("unsupported");
                    }
                    result.page.observe(&item, p, at);
                    at.entry += 1;
                    return Ok(true);
                }
                at.offset = start.offset;
                if !result.page.add(item, p, at, BODY - overhead, run, &q) {
                    next = Some(at);
                    return Ok(false);
                }
                at.entry += 1;
                Ok(fragment.is_none())
            },
        )
        .map_err(ReadError::store)?;
        if fragment.is_some() || next.is_some() || (result.ambiguous && !q.latest) {
            break;
        }
    }
    if inventory::listing(reader, &run.name).await? != run.inventory.listing {
        return Err(changed());
    }
    if let Some((identity, _)) = fragment {
        let piece = result.page.fragment.ok_or_else(changed)?;
        if piece["identity"] != identity {
            return Err(changed());
        }
        return Ok(json!({"generation":run.generation,"fragment":piece}).to_string());
    }
    if let Some(mut cursor) = next.filter(|_| aggregate) {
        pending.serial = pending.serial.wrapping_add(1);
        cursor.serial = pending.serial;
        let token = cursor.token(run, &request);
        pending.scans.truncate(3);
        pending.scans.push_front((token.clone(), result));
        return Page::default().finish(reply, Some(token));
    }
    if result.uncertain.is_some() && result.uncertain >= result.best {
        return Page {
            status: Some("unavailable".to_owned()),
            ..Page::default()
        }
        .finish(reply, None);
    }
    let Accumulator {
        mut page,
        winner,
        envelope,
        ambiguous,
        ..
    } = result;
    if let Some(winner) = winner {
        let (k, _) = run
            .sorted
            .iter()
            .find(|(k, _)| k.id(&run.name) == winner)
            .ok_or_else(changed)?;
        reply = header(run, &q, k);
    }
    if q.mode == "overview" {
        envelope.finish(&q, &mut page, &mut reply);
    }
    if q.mode == "point" && page.status.as_deref() == Some("no_sample") {
        page.items.clear();
        page.actual = None;
    }
    if ambiguous {
        page = Page {
            status: Some("ambiguous".to_owned()),
            ..Page::default()
        };
    }
    page.finish(reply, next.or(more_experts).map(|c| c.token(run, &q)))
}
