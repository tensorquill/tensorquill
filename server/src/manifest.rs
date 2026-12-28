//! The same privacy rules as the SDK for labels, setup and config from older senders, folders and stores.
//! Only the caller knows whether its data is private. These checks catch recognizable mistakes.

pub(crate) mod restart;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::net::Ipv4Addr;
use std::sync::LazyLock;

use percent_encoding::percent_decode_str;
use regex::Regex;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::value::RawValue;
use url::Url;

const CREDENTIAL: &str = "<redacted:credential>";
const PATH: &str = "<redacted:private_path>";
const BAD_URI: &str = "<redacted:unparseable_uri>";

fn marker(text: &str, depth: u8) -> Option<&'static str> {
    // A legacy leaf at the reader's limit cannot gain another enclosing object.
    let at_limit = usize::from(depth) >= crate::convert::MAX_DEPTH;
    match text {
        CREDENTIAL if at_limit => Some(r#""<redacted:credential>""#),
        PATH if at_limit => Some(r#""<redacted:private_path>""#),
        BAD_URI if at_limit => Some(r#""<redacted:unparseable_uri>""#),
        CREDENTIAL => Some(r#"{"_tq_redacted":"redacted_credential"}"#),
        PATH => Some(r#"{"_tq_redacted":"redacted_private_path"}"#),
        BAD_URI => Some(r#"{"_tq_redacted":"redacted_unparseable_uri"}"#),
        _ => None,
    }
}

fn secret(key: &str) -> bool {
    secret_key(key, str::to_ascii_lowercase)
}

pub(crate) fn secret_key(key: &str, lowercase: fn(&str) -> String) -> bool {
    static ACRONYM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([A-Z])([A-Z][a-z])").unwrap());
    static CAMEL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([a-z0-9])([A-Z])").unwrap());
    static SEPARATOR: LazyLock<Regex> = LazyLock::new(|| Regex::new("[^a-z0-9]+").unwrap());
    static TRAINING: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:(?:pad|eos|bos|unk|sep|cls|mask)_token(?:_i_?ds?)?|token_(?:i_?ds?|type_i_?ds|entropy))$")
            .unwrap()
    });
    static SECRET: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?:^|_)(?:token|secret|password|passwd|pwd|api_?key|access_?key|private_?key|auth|authorization|bearer",
            r"|cookie|credentials?|dsn|signing_?key|webhook_?url)(?:_|$)"
        ))
        .unwrap()
    });
    let split = ACRONYM.replace_all(key, "${1}_${2}");
    let split = CAMEL.replace_all(&split, "${1}_${2}");
    for form in [key, &split] {
        let lower = lowercase(form);
        let normalized = SEPARATOR.replace_all(&lower, "_");
        let normalized = normalized.trim_matches('_');
        if TRAINING.is_match(normalized) {
            return false;
        }
        if SECRET.is_match(normalized) {
            return true;
        }
    }
    false
}

// `hf_` or `sk-` and 17 or more letters, digits, `_` and `-` is read as a key. A name of that shape (a module or a
// run named so) is replaced too: a key chosen by hand or issued with a separator cannot be told from a name.
static TOKEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?:^|[^A-Za-z0-9])(?:gh[pousr]_|github_pat_|(?:hf_|sk-)[A-Za-z0-9_-]{17,}|(?:AKIA|ASIA)[A-Z0-9]{16}",
        r"|AIza[A-Za-z0-9_-]{35}|xox[baprs]-|glpat-|wandb_[a-zA-Z0-9_-]{20,})|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----",
        r"|(?:^|[^a-zA-Z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
        r"|(?i:\b(?:Bearer|Basic)\s+\S+)"
    ))
    .unwrap()
});

fn has_credential(value: &str) -> bool {
    // Leave the value for the next match, as in --set=clientSecret=...
    static ASSIGNMENT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"([\w.-]+)(?:\\*['"])?\s*([:=])\s*"#).unwrap());
    // A signature of a signed query, also with no scheme before it, with `=` and a value. `X-Amz-Signature`,
    // `X-Goog-Signature`, `X-OSS-Signature` or `q-signature` in any case, at the start or after any character but an
    // ASCII letter or digit, as these names are nothing else (`a=1 & X-Amz-Signature=x`, `k;q-signature=x`,
    // `my-x-amz-signature=x`; not `myx-amz-signature=x`). `sig` or `Signature` in any case only directly after a `?`,
    // `&` or `&amp;` that is not at the start and follows a character other than ASCII white space (the six below).
    // Kept, as accepted limits, since a setting named `sig` is ordinary: a short key not directly after its `?` or
    // `&` (`k?a=1& sig=x`, `k;sig=x`, `sig=x`) or whose `?` or `&` follows white space (`h/k ?sig=x`;
    // `h/k ?sv=1&sig=x` is replaced); any of the six names with `:` in place of `=` (`X-Amz-Signature: x`) and a
    // value in quotes. Kept too: the short keys outside a query (`signature: x`, `sig=0.5`), a percent-encoded `&`,
    // `=` or key and, before a short key, the numeric forms of the ampersand (`&#38;`).
    static MAKERS_SIGNATURE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?:^|[^A-Za-z0-9])(?:[Xx]-(?:[Aa][Mm][Zz]|[Gg][Oo][Oo][Gg]|[Oo][Ss][Ss])-|[Qq]-)",
            r"[Ss][Ii][Gg][Nn][Aa][Tt][Uu][Rr][Ee]=[A-Za-z0-9%+/_.~-]"
        ))
        .unwrap()
    });
    static QUERY_KEY: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?:&[Aa][Mm][Pp];|[?&])([A-Za-z-]+)=[A-Za-z0-9%+/_.~-]").unwrap());
    TOKEN.is_match(value)
        || MAKERS_SIGNATURE.is_match(value)
        || QUERY_KEY.captures_iter(value).any(|m| {
            let start = m.get(0).unwrap().start();
            start > 0
                && !value[..start].ends_with([' ', '\t', '\n', '\r', '\x0b', '\x0c'])
                && matches!(m[1].to_ascii_lowercase().as_str(), "sig" | "signature")
        })
        || ASSIGNMENT.captures_iter(value).any(|m| {
            let assignment = m.get(0).unwrap();
            let host_port = &m[2] == ":" && value[..assignment.start()].ends_with("://");
            assignment.end() < value.len() && !host_port && secret(&m[1])
        })
}

// The URL parser accepts shorthand IPv4 and treats non-HTTP hosts as opaque.
fn valid_hostname(name: &str, parsed: &Url) -> bool {
    static FORMAT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\p{Cf}").unwrap());
    // These characters introduce /, ?, #, @ or : under Unicode NFKC normalization.
    const AMBIGUOUS: &str = "⁇⁈⁉℀℁℅℆⩴︓︖﹕﹖﹟﹫＃／：？＠";
    let Ok(name) = percent_decode_str(name).decode_utf8() else {
        return false;
    };
    if FORMAT.is_match(&name)
        || name
            .chars()
            .any(|c| c.is_ascii_control() || c.is_whitespace() || r"|<>^%/#?@:\[]".contains(c) || AMBIGUOUS.contains(c))
    {
        return false;
    }
    // For a numeric host the decoded spelling itself must be dotted decimal, before URL normalization.
    if matches!(parsed.host(), Some(url::Host::Ipv4(_)))
        || (name.contains('.') && name.bytes().all(|b| b.is_ascii_digit() || b == b'.'))
    {
        return name.strip_suffix('.').unwrap_or(&name).parse::<Ipv4Addr>().is_ok();
    }
    true
}

static FILE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bfile\s*(?::|//)").unwrap());
static MALFORMED: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:https?|s3a?|gs|gcs|az|abfss?|ftps?|wss?)\s*(?://|:)").unwrap());

fn url(raw: &str) -> String {
    let (scheme, rest) = raw.split_once("://").unwrap();
    // Validate with url, but keep the caller's spelling of host, port and path.
    let (authority, tail) = rest.split_at(rest.find(['/', '?', '#']).unwrap_or(rest.len()));
    if raw.contains('\\') || raw.chars().any(char::is_control) {
        return BAD_URI.into();
    }
    if authority.matches('@').count() > 1 || tail.contains('@') {
        return CREDENTIAL.into();
    }
    let host = authority.rsplit('@').next().unwrap();
    let Ok(parsed) = Url::parse(raw) else {
        return BAD_URI.into();
    };
    if host.is_empty()
        || host.ends_with(':')
        || host.contains(';')
        || !parsed.has_host()
        || (!host.starts_with('[') && !valid_hostname(host.split(':').next().unwrap(), &parsed))
    {
        return BAD_URI.into();
    }
    let path = tail.split([';', '?', '#']).next().unwrap();
    // Adjacent URLs can share one match. Keep ordinary segments such as /file:443/https:/train.
    if FILE
        .find_iter(path)
        .any(|m| !path[..m.start()].ends_with('/') || (m.as_str().ends_with(':') && path[m.end()..].starts_with("//")))
    {
        return PATH.into();
    }
    if path.contains("://") || MALFORMED.find_iter(path).any(|m| !path[..m.start()].ends_with('/')) {
        return BAD_URI.into();
    }
    let clean = format!("{scheme}://{host}{path}");
    if has_credential(&clean) {
        CREDENTIAL.into()
    } else {
        clean
    }
}

fn text(value: &str) -> (Cow<'_, str>, &'static str) {
    static URI: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-zA-Z][a-zA-Z0-9+.-]{0,15}://\S*").unwrap());
    static OPTION: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^--[a-zA-Z][\w-]*(?:\s+\d+)?$").unwrap());
    const ABSOLUTE_PATH: &str = concat!(
        r"(?:/(?:Users|home|root|mnt|Volumes|scratch|workspace|data|tmp|var|private|opt)(?:/|$)",
        r"|[a-zA-Z]:[\\/]|\\\\|~[\\/])"
    );
    const BOUNDARY: &str = r#"(?:^|[\s="'`<>|“”‘’(\[{,;])"#;
    // A private root directly behind a flag, one hyphen and one letter at a boundary (`-I/home/alice/x`,
    // `CFLAGS=-I/home/alice/x`); a drive letter, two backslashes, `~/` or `//` behind a flag is not taken, and a flag
    // of more than one letter glued to its path is kept like a word before a root (`--train/data/num_workers=4`), so
    // a private path behind one is shown, an accepted limit (`-isystem/home/alice/include`).
    const ROOT: &str = r"/(?:Users|home|root|mnt|Volumes|scratch|workspace|data|tmp|var|private|opt)(?:/|$)";
    static LOCAL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(&format!(
            r"{BOUNDARY}(?:{ABSOLUTE_PATH}|//|-[A-Za-z]{ROOT})|(?:^|[\\/])\.\.[\\/]"
        ))
        .unwrap()
    });
    static PATH_LIST: LazyLock<Regex> = LazyLock::new(|| Regex::new(&format!(":{ABSOLUTE_PATH}")).unwrap());
    // `/Users/`, `/mnt/` or `/Volumes/` after any character, and a path that begins with `/` at a boundary, behind a
    // flag at a boundary (`-I/gpfs/home/alice/x`) or directly after a colon (not the `//` of a URL) and runs through
    // `/home/`, `/root/` or `/private/` before the next boundary (`key:/gpfs/home/alice/x`, also
    // `git@host:/org/private/repo.git`, which cannot be told from it). Looked for outside a URL. The SDK's copy tries
    // only the first such colon between two boundaries, which gives the same answer and keeps its search linear.
    // Shown, as accepted limits: such a path behind other punctuation or with a space in its leading part
    // (`x-/gpfs/home/a/b`, `/My Drive/home/alice/x`); a root behind a word is kept by design (`run_7/home/alice/x`).
    static GLUED: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(&format!(
            r#"/(?:Users|mnt|Volumes)/|(?:{BOUNDARY}(?:-[A-Za-z])?/|:/[^/\s="'`<>|“”‘’(\[{{,;])[^\s="'`<>|“”‘’(\[{{,;]*/(?:home|root|private)/"#
        ))
        .unwrap()
    });
    // The words "the file: x" are no URI: a colon, a space and one word with no slash in it.
    static ONE_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s+[^\s/\\]+(?:\s|$)").unwrap());
    // Never probe authorities for broken schemes. A host and port can look like one (http://s3:9000).
    let mut urls = URI.find_iter(value);
    let mut end = 0;
    let mut signed = false;
    loop {
        let current = urls.next();
        let gap = value[end..current.map_or(value.len(), |m| m.start())].trim();
        if FILE
            .find_iter(gap)
            .any(|m| !(m.as_str().ends_with(':') && ONE_WORD.is_match(&gap[m.end()..])))
            || current.is_some_and(|m| m.as_str().split_once(':').unwrap().0.eq_ignore_ascii_case("file"))
        {
            return (PATH.into(), "redacted_private_path");
        }
        // A space can leave part of a password or signed query outside the match.
        if gap.contains("://")
            || MALFORMED.is_match(gap)
            || (end != 0
                && !gap.is_empty()
                && (value[..end].ends_with(':')
                    || gap.starts_with(':')
                    || gap.contains(['@', ';', '#', '?', '&'])
                    || (signed && !OPTION.is_match(gap))))
        {
            return (BAD_URI.into(), "redacted_unparseable_uri");
        }
        // A colon can introduce a local path here, but is also valid inside a remote URL.
        if PATH_LIST.is_match(gap) {
            return (PATH.into(), "redacted_private_path");
        }
        let Some(current) = current else { break };
        signed = current.as_str().contains([';', '#', '?']);
        end = current.end();
    }
    // Count one change per text. Stripping userinfo alone is a credential redaction.
    let mut reason = "redacted_signed_url";
    let mut private_path = false;
    let clean = URI.replace_all(value, |m: &regex::Captures<'_>| {
        let raw = &m[0];
        let clean = url(raw);
        match clean.as_str() {
            PATH => private_path = true,
            CREDENTIAL => reason = "redacted_credential",
            BAD_URI if reason != "redacted_credential" => reason = "redacted_unparseable_uri",
            _ if clean != raw
                && raw
                    .split_once('@')
                    .is_some_and(|(_, rest)| !rest.contains([';', '?', '#'])) =>
            {
                reason = "redacted_credential";
            }
            _ => {}
        }
        clean
    });
    if private_path || LOCAL.is_match(&clean) || GLUED.is_match(&URI.replace_all(&clean, " ")) {
        (PATH.into(), "redacted_private_path")
    } else if has_credential(&clean) {
        (CREDENTIAL.into(), "redacted_credential")
    } else {
        (clean, reason)
    }
}

#[derive(Default)]
struct Counts {
    values: BTreeMap<&'static str, u64>,
    samples: Option<Vec<String>>,
    additional: Option<u64>,
    changed: bool,
}

impl Counts {
    fn record(&mut self, reason: &'static str) {
        self.changed = true;
        let n = self.values.entry(reason).or_default();
        *n = n.saturating_add(1);
    }

    // Never retain arbitrary example keys or paths. New samples use only numeric
    // positions in the supplied configuration, with no caller-provided label.
    fn restore(&mut self, fields: &mut Vec<(String, &RawValue)>) {
        let Some(i) = fields.iter().rposition(|(key, _)| key == "omissions_and_redactions") else {
            return;
        };
        let (_, old) = fields.remove(i);
        let remaining = fields.len();
        fields.retain(|(key, _)| key != "omissions_and_redactions");
        let ledger = members(old.get()).unwrap_or_default();
        let counts = ledger
            .iter()
            .rev()
            .find(|(key, _)| key == "counts")
            .and_then(|(_, v)| members(v.get()));
        let counts = counts.unwrap_or_default();
        if let Some((_, paths)) = ledger.iter().rev().find(|(key, _)| key == "sample_paths") {
            if let Ok(paths) = serde_json::from_str::<Vec<String>>(paths.get()) {
                let safe: Vec<_> = paths
                    .iter()
                    .take(32)
                    .filter(|s| {
                        s.len() <= 94
                            && s.strip_prefix("config.").is_some_and(|tail| {
                                tail.split('.').count() <= 32
                                    && tail.split('.').all(|pos| {
                                        (1..=10).contains(&pos.len()) && pos.bytes().all(|b| b.is_ascii_digit())
                                    })
                            })
                    })
                    .cloned()
                    .collect();
                self.changed |= safe.len() != paths.len();
                self.samples = Some(safe);
            }
        }
        self.additional = ledger
            .iter()
            .rev()
            .find(|(key, _)| key == "additional_paths_omitted")
            .and_then(|(_, v)| serde_json::from_str::<u64>(v.get()).ok());
        let known = 1 + usize::from(self.samples.is_some()) + usize::from(self.additional.is_some());
        self.changed |= remaining != fields.len() || ledger.len() != known || counts.is_empty();
        for reason in [
            "redacted_signed_url",
            "redacted_credential",
            "redacted_private_path",
            "redacted_unparseable_uri",
            "field_truncated_size_limit",
            "keys_omitted",
            "tags_omitted",
            "setup_fields_omitted",
        ] {
            if let Some((_, raw)) = counts.iter().rev().find(|(key, _)| key == reason) {
                if let Ok(n) = serde_json::from_str::<u64>(raw.get()) {
                    self.values.insert(reason, n);
                }
            }
        }
        self.changed |= counts.len() != self.values.len();
    }
}

fn counted_text<'a>(field: &str, value: &'a str, counts: &mut Counts) -> Cow<'a, str> {
    let (clean, reason) = text(value);
    if clean != value {
        counts.record(reason);
        if field == "project" {
            return "redacted".into();
        }
    }
    clean
}

pub(crate) fn label(field: &str, value: &str) -> String {
    counted_text(field, value, &mut Counts::default()).into_owned()
}

// Keep the input order and the raw bytes of numbers, including 128-bit seeds next to redacted fields.
// Walking every occurrence also covers a private value shadowed by a repeated key.
struct Members;

impl<'de> Visitor<'de> for Members {
    type Value = Vec<(String, &'de RawValue)>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON object")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut fields = Vec::new();
        while let Some(pair) = map.next_entry()? {
            fields.push(pair);
        }
        Ok(fields)
    }
}

fn members(raw: &str) -> Option<Vec<(String, &RawValue)>> {
    let mut input = serde_json::Deserializer::from_str(raw);
    let fields = input.deserialize_map(Members).ok()?;
    input.end().ok()?;
    Some(fields)
}

fn already_masked(raw: &str, depth: u8) -> bool {
    if usize::from(depth) >= crate::convert::MAX_DEPTH && raw.starts_with('"') {
        return serde_json::from_str::<String>(raw).is_ok_and(|value| value == CREDENTIAL);
    }
    raw.starts_with('{')
        && members(raw).is_some_and(|fields| {
            matches!(fields.as_slice(), [(key, value)] if key == "_tq_redacted" &&
            serde_json::from_str::<String>(value.get()).is_ok_and(|value| value == "redacted_credential"))
        })
}

/// Leave clean documents byte-exact. The reader may also receive text from an older catalog.
pub(crate) fn sanitize(raw: &str) -> Option<Cow<'_, str>> {
    let mut out = String::new();
    let mut counts = Counts::default();
    write(raw.trim_ascii(), "", &mut out, 0, &mut counts)?;
    if !counts.changed {
        return Some(Cow::Borrowed(raw));
    }
    // Ingest charges the length of this buffer while a write is pending.
    out.shrink_to_fit();
    Some(Cow::Owned(out))
}

fn write(raw: &str, field: &str, out: &mut String, depth: u8, counts: &mut Counts) -> Option<()> {
    // RawValue skips validation of nested containers against serde_json's recursion limit.
    if depth >= 128 {
        return None;
    }
    match raw.as_bytes().first()? {
        b'{' => {
            let mut fields = members(raw)?;
            if depth == 0 {
                counts.restore(&mut fields);
            }
            let mut keys: HashSet<_> = fields.iter().map(|(key, _)| key.clone()).collect();
            // Resolve duplicate inputs before giving distinct keys that scrub to the same name a suffix.
            if depth > 0 && keys.len() != fields.len() {
                let mut last: HashMap<_, _> = fields.iter().cloned().collect();
                fields.retain_mut(|(key, value)| {
                    let Some(latest) = last.remove(key) else {
                        return false;
                    };
                    *value = latest;
                    true
                });
                counts.changed = true;
            }
            // Setup keys are schema names. A redacted value must not reveal its old length.
            if field == "setup"
                && keys.contains("cut_from_length")
                && fields.iter().any(|(key, raw)| {
                    key == "value" && serde_json::from_str::<String>(raw.get()).is_ok_and(|s| text(&s).0 != s)
                })
            {
                fields.retain(|(key, _)| key != "cut_from_length");
            }
            let mut suffixes = HashMap::new();
            out.push('{');
            for (i, (key, value)) in fields.into_iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                let mut name = Cow::Borrowed(key.as_str());
                let mut replace = None;
                if !field.is_empty() && field != "setup" {
                    name = counted_text("config", &key, counts);
                    if name != key {
                        replace = marker(&name, depth + 1);
                    }
                    if replace.is_none() && secret(&name) && value.get() != "null" {
                        let mask = marker(CREDENTIAL, depth + 1)?;
                        if !already_masked(value.get(), depth + 1) {
                            counts.record("redacted_credential");
                        }
                        replace = Some(mask);
                    }
                    if name != key && !keys.insert(name.to_string()) {
                        let base = if marker(&name, depth + 1).is_some() {
                            name.to_string()
                        } else {
                            "<redacted:key>".into()
                        };
                        let n = suffixes.entry(base.clone()).or_insert(1);
                        loop {
                            *n += 1;
                            name = Cow::Owned(format!("{base}#{n}"));
                            if keys.insert(name.to_string()) {
                                break;
                            }
                        }
                    }
                }
                out.push_str(&serde_json::to_string(&name).ok()?);
                out.push(':');
                if let Some(replacement) = replace {
                    out.push_str(replacement);
                } else if field == "setup" {
                    write(value.get(), field, out, depth + 1, counts)?;
                } else if !field.is_empty() {
                    write(value.get(), "config", out, depth + 1, counts)?;
                } else if matches!(key.as_str(), "project" | "name" | "group" | "role" | "tags" | "config") {
                    write(value.get(), &key, out, depth + 1, counts)?;
                } else if matches!(
                    key.as_str(),
                    "readers"
                        | "numerical_settings"
                        | "hardware"
                        | "earlier_attempts"
                        | "capture"
                        | "sdk_version"
                        | "torch_version"
                        | "python_version"
                        | "versions"
                        | "git"
                        | "distributed"
                        | "run_id_source"
                ) {
                    write(value.get(), "setup", out, depth + 1, counts)?;
                } else {
                    out.push_str(value.get());
                }
            }
            if depth == 0 && !counts.values.is_empty() {
                if !keys.is_empty() {
                    out.push(',');
                }
                out.push_str(r#""omissions_and_redactions":{"counts":"#);
                out.push_str(&serde_json::to_string(&counts.values).ok()?);
                if let Some(paths) = &counts.samples {
                    out.push_str(r#","sample_paths":"#);
                    out.push_str(&serde_json::to_string(paths).ok()?);
                }
                if counts.additional.is_some() || counts.samples.is_some() {
                    let total: u128 = counts.values.values().copied().map(u128::from).sum();
                    let sampled = counts.samples.as_ref().map_or(0, Vec::len) as u128;
                    let n = u64::try_from(total.saturating_sub(sampled)).unwrap_or(u64::MAX);
                    counts.changed |= counts.additional != Some(n);
                    out.push_str(r#","additional_paths_omitted":"#);
                    out.push_str(&n.to_string());
                }
                out.push('}');
            }
            out.push('}');
        }
        b'[' => {
            let items = serde_json::from_str::<Vec<&RawValue>>(raw).ok()?;
            // Setup strings stay labels at any depth. For tags only the immediate items do.
            let item_field = if field == "setup" || (field == "tags" && depth == 1) {
                field
            } else {
                "config"
            };
            out.push('[');
            for (i, value) in items.into_iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                write(value.get(), item_field, out, depth + 1, counts)?;
            }
            out.push(']');
        }
        b'"' => {
            let value = serde_json::from_str::<String>(raw).ok()?;
            let clean = counted_text(field, &value, counts);
            if let Some(replacement) = marker(&clean, depth).filter(|_| clean != value && field == "config") {
                out.push_str(replacement);
            } else {
                out.push_str(&serde_json::to_string(&clean).ok()?);
            }
        }
        _ => out.push_str(raw),
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::{sanitize, text, CREDENTIAL, PATH};

    fn clean(value: &str) -> String {
        text(value).0.into_owned()
    }

    #[test]
    fn a_private_path_after_any_character_or_through_a_home_folder_is_replaced_and_a_relative_path_is_kept() {
        for value in [
            "www/Users/alice/secret-project/ckpt.pt",
            "run7/mnt/disk/secret/ckpt.pt",
            "nas1/Volumes/Data/x",
            "cafe\u{301}/Users/alice/x",
            "x-/Users/a/b",
            "/c/Users/alice",
            "/gpfs/home/alice/x",
            "/export/home/alice",
            "--out=/work/root/.cache/x",
            "/srv/private/alice/x",
            "saved to www/Users/alice/secret-project/ckpt.pt",
            "s3://bucket/train www/Users/alice/secret-project/ckpt.pt",
            "key:/gpfs/home/alice/x",
            "rsync host:/gpfs/home/alice/x .",
            "-v cache:/work/root/.cache",
            "see:/lustre/home/bob",
            "copied key:/gpfs/home/alice/x at step 3",
            "key:/gpfs:x/home/alice",
            "git@host:/org/private/repo.git",
        ] {
            assert_eq!(clean(value), PATH, "{value}");
        }
        for value in [
            "https://bucket.example/Users/alice/train",
            "s3://bucket/data/train",
            "--data gs://bucket/home/train --epochs 2",
            "org/home",
            "org/home/x",
            "eval/private/accuracy",
            "lb/private/auc",
            "tree/root/split_gain",
            "val/home/loss",
            "datasets/private/train.jsonl",
            "configs/private/base.yaml",
            "the scalar eval/private/accuracy fell at step 40",
            "run_7/home/alice/x",
            "github.com/home/alice/x",
            "outputs/data/run1",
            "train/opt/lr",
            "eval/tmp/loss",
            "https://github.com/org/private/x",
            "s3://bucket/home/train",
            "abc://bucket/home/x",
            "hf://datasets/org/private/x",
            "https://h/gpfs/home/a",
            "localhost:8080/home/index",
            "at 12:30 the eval/home/loss rose",
            "ratio 1:2/home",
            "git@github.com:org/private/repo.git",
        ] {
            assert_eq!(clean(value), value);
        }
    }

    #[test]
    fn the_words_the_file_are_no_file_uri_and_a_file_uri_is_still_replaced() {
        for value in ["the file: x", "loaded the file: x at step 3", "the file : x"] {
            assert_eq!(clean(value), value);
        }
        for value in [
            "file:///Users/alice/x",
            "file:/home/u/x",
            "file:x",
            "a file:x",
            "file ://x",
            "file //x",
            "the file: /etc/passwd",
            "the file: etc/passwd",
            "the file: ./x",
            "the file:",
            "the file: s3://bucket/x",
            "see file:///etc/passwd now",
        ] {
            assert_eq!(clean(value), PATH, "{value}");
        }
    }

    #[test]
    fn a_token_with_a_separator_behind_hf_is_replaced() {
        for token in [
            "hf_oauth_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789abcd",
            "hf_oauth__refresh_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
            "hf_Ab-CdEfGhIjKlMnOpQrStUvWxYz012345",
        ] {
            for value in [
                token.to_string(),
                format!("--token {token}"),
                format!("the hub was read with {token} at step 3"),
            ] {
                assert_eq!(clean(&value), CREDENTIAL, "{value}");
            }
        }
    }

    /// The limit of the rule: a key issued with a separator cannot be told from a name, so a module or a run
    /// named with 17 or more letters, digits, `_` and `-` behind `hf_` is replaced.
    #[test]
    fn a_name_shaped_like_a_key_behind_hf_is_replaced_too() {
        for value in [
            "hf_vision_text_dual_encoder.vision_model",
            "hf_hub_download_timeout",
            "hf_wav2vec2_large_960h_lv60",
            "hf_llama3_8b_instruct_lora",
            "hf_roberta_large_mnli_3epochs",
            "hf_model_v2_checkpoint_1000",
            "hf_ViT_base_patch16_224",
            "The gradient norm of hf_vision_text_dual_encoder.vision_model rose at step 3.",
        ] {
            assert_eq!(clean(value), CREDENTIAL, "{value}");
        }
    }

    #[test]
    fn a_short_run_behind_hf_or_sk_is_kept() {
        for value in [
            "hf_hub_cache",
            "hf_token_path",
            "hf_model.encoder.layers.0",
            "sk-learn",
            "sk-learn.metrics",
            "The gradient norm of hf_model.encoder.layers.0 rose at step 3.",
        ] {
            assert_eq!(clean(value), value);
        }
    }

    #[test]
    fn a_key_of_plain_words_is_replaced_in_a_field_and_in_a_sentence() {
        for key in [
            "sk-my-local-vllm-key",
            "sk-litellm-master-key",
            "sk-learn-baseline-accuracy-top1",
            "hf_distilbertbaseuncasedfinetuned",
        ] {
            for value in [
                key.to_string(),
                format!("--api-key {key}"),
                format!("the server was started with {key} at step 3"),
            ] {
                assert_eq!(clean(&value), CREDENTIAL, "{value}");
            }
        }
    }

    #[test]
    fn a_signature_in_a_query_with_no_scheme_is_replaced_and_a_signature_outside_a_query_is_kept() {
        for value in [
            "acct.blob.core.windows.net/c/blob.pt?sv=2022-11-02&se=2026-12-31T00%3A00%3A00Z&sr=b&sp=r&sig=Zm9vYmFyYmF6cXV4Zm9vYmFyYmF6cXV4Zm9vYmFyYg%3D%3D",
            "bucket.s3.amazonaws.com/k?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=deadbeefdeadbeef",
            "storage.googleapis.com/bucket/obj?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Signature=0a1b2c3d",
            "name?Signature=abcdef0123456789&Expires=1700000000&Key-Pair-Id=APKAEXAMPLE",
            "name?X-Amz-Signature=deadbeefdeadbeefdeadbeefdeadbeef",
            "see name?X-Amz-Signature=deadbeef here",
            "ckpt?sig=abc123",
            "ckpt?SIG=abc123",
            "obj?x-goog-signature=0a1b2c3d",
            "acct.blob.core.windows.net/c/b.pt?sv=2022-11-02&amp;sr=b&amp;sig=Zm9vYmFy%3D",
            "bucket.oss-cn-hangzhou.aliyuncs.com/k?x-oss-signature=deadbeef",
            "b.cos.ap-guangzhou.myqcloud.com/k?q-sign-algorithm=sha1&q-signature=deadbeef",
            "h/k ?sv=1&sig=abc",
            "name?X-OSS-Signature=deadbeef",
            "k?sv=1&AMP;Sig=abc",
        ] {
            assert_eq!(clean(value), CREDENTIAL, "{value}");
        }
        for value in [
            "signature: abcdef",
            "sig=0.5",
            "noise sig=0.1",
            "run?key=value",
            "what?",
            "is it ok?yes=no",
            "loss?lr=0.1",
            "ckpt?sig=",
            "ckpt?signatures=abc",
            "a &amp;sig=abc",
            "R&amp;D sig=0.5",
            "x&amp;sigma=0.5",
            "lr=0.1&amp;sign=1",
            "h/k ?sig=abc",
        ] {
            assert_eq!(clean(value), value);
        }
    }

    #[test]
    fn a_makers_signature_key_is_replaced_at_any_boundary_and_a_short_key_needs_its_query() {
        for value in [
            "params: a=1 & X-Amz-Signature=deadbeef",
            "X-Amz-Signature=deadbeef",
            "x-goog-signature=abcd1234 in the log",
            "see k?a=1;X-Amz-Signature=deadbeef",
            "k;X-OSS-Signature=deadbeef",
            "(q-signature=deadbeef)",
            "\"X-Amz-Signature=deadbeef\"",
            "a,X-Goog-Signature=deadbeef",
            "k?a=1&amp; x-oss-signature=deadbeef",
            "--x-amz-signature=deadbeef",
            "my-x-amz-signature=deadbeef",
            "run_x-amz-signature=deadbeef",
            "got h/k?a=1& X-Amz-Signature=deadbeef here",
        ] {
            assert_eq!(clean(value), CREDENTIAL, "{value}");
        }
        for value in [
            "sig=0.5 lr=0.1",
            "k?a=1& sig=abc",
            "k;sig=abc",
            "myx-amz-signature=deadbeef",
            "x-amz-signatures=deadbeef",
            "X-Amz-Signature=",
            "the X-Amz-Signature header",
        ] {
            assert_eq!(clean(value), value);
        }
    }

    #[test]
    fn a_private_path_glued_behind_a_flag_is_replaced_and_a_hyphen_inside_a_word_is_kept() {
        for value in [
            "-I/home/alice/include",
            "-L/home/alice/lib -ltorch",
            "CFLAGS=-I/home/alice/include",
            "-I/gpfs/home/alice/include",
            "gcc -O2 -I/home/alice/include x.c",
            "-o/tmp/out",
        ] {
            assert_eq!(clean(value), PATH, "{value}");
        }
        for value in [
            "eval-A/home/loss",
            "run-b/data/x",
            "top-k/tmp/acc",
            "./gpfs/home/alice/x",
            "outputs/data/run1",
            "-lr/1e-3",
            "--lr/decay",
            "-I",
            "-isystem/home/alice/include",
            "--sysroot/opt/alice",
            "python train.py --train/opt/lr=0.1 --seed 3",
            "--train/data/num_workers=4",
            "--eval/data/batch_size 32",
            "-train/data/x",
            "--opt/lr=0.1",
            "--logs/eval/private/accuracy",
        ] {
            assert_eq!(clean(value), value);
        }
    }

    /// The table both copies read: every row of the shared fixture comes out of the server's copy as the SDK
    /// gives it.
    #[test]
    fn the_shared_fixture_reads_as_the_sdk_reads_it() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../sdk/tests/fixtures/manifest_privacy.json")).unwrap();
        let input = fixture["input"].to_string();
        let read = sanitize(&input).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&read).unwrap(),
            fixture["expected"]
        );
    }

    /// 10,000 keys of each shape, drawn with a fixed seed: alone, as a word of a sentence, and with the parts of
    /// a module's name after it.
    #[test]
    fn every_real_key_shape_is_still_replaced() {
        const LETTERS_AND_DIGITS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        const WITH_SEPARATORS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
        let shapes: [(&str, &[u8], u64, u64); 6] = [
            ("hf_", WITH_SEPARATORS, 34, 34),
            ("sk-", LETTERS_AND_DIGITS, 48, 48),
            ("sk-proj-", WITH_SEPARATORS, 100, 160),
            ("sk-ant-api03-", WITH_SEPARATORS, 93, 93),
            ("hf_", LETTERS_AND_DIGITS, 34, 34),
            ("sk-", b"0123456789abcdef", 32, 32),
        ];
        let mut state = 20_261_224_u64;
        let mut draw = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for (prefix, alphabet, shortest, longest) in shapes {
            for _ in 0..10_000 {
                let length = shortest + draw() % (longest - shortest + 1);
                let mut key = String::from(prefix);
                for _ in 0..length {
                    key.push(char::from(alphabet[(draw() % alphabet.len() as u64) as usize]));
                }
                assert_eq!(clean(&key), CREDENTIAL, "{key}");
                assert_eq!(clean(&format!("the key is {key}.")), CREDENTIAL, "{key}");
                assert_eq!(clean(&format!("{key}.layers.0")), CREDENTIAL, "{key}");
            }
        }
    }
}
