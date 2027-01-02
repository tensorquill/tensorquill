//! The page `--ui` serves: the files of `server/ui/`, compiled into the binary, answered by the read API's one
//! fallback handler (`http::answer`) after its `Host` and `Origin` checks, for `GET` and `HEAD` only. Without
//! `--ui` none of these paths is served and every answer is as it was before the page existed.
//!
//! `/` is the page (`index.html`) and `/ui/<name>` each other file, looked up by its exact name in [`FILES`]: a
//! path that is not listed there, one with `..` or a percent escape in it among them, is `404` and nothing is read
//! from disk. The page asks for every file and every read relative to its own URL (`./ui/app.css`, `./v1/runs`), so
//! it works under a proxy's path prefix.
//!
//! Every file is sent with [`PAGE_CSP`] (which holds `frame-ancestors 'none'` beside `X-Frame-Options: DENY`, sent
//! on every answer), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-cache`
//! and an `ETag` of its bytes: a browser keeps the file and asks again each time, and a request whose
//! `If-None-Match` names the tag is `304` with no body. The names carry no version, so a long cache would keep an
//! older page past an upgrade of the binary.

/// The page's Content-Security-Policy: everything from this server only, no inline script or style, no frame.
pub const PAGE_CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; \
                            font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; \
                            form-action 'none'";

const HTML: &str = "text/html; charset=utf-8";
const CSS: &str = "text/css; charset=utf-8";
const JS: &str = "text/javascript; charset=utf-8";
const TEXT: &str = "text/plain; charset=utf-8";
const SVG: &str = "image/svg+xml";
const WOFF2: &str = "font/woff2";

/// One file of the page: its name under `server/ui/`, its content type and its bytes.
pub struct File {
    pub name: &'static str,
    pub content_type: &'static str,
    pub bytes: &'static [u8],
}

macro_rules! file {
    ($name:literal, $content_type:expr) => {
        File {
            name: $name,
            content_type: $content_type,
            bytes: include_bytes!(concat!("../ui/", $name)),
        }
    };
}

/// Every file under `server/ui/`, and nothing else: a test holds the list to the folder.
pub static FILES: &[File] = &[
    file!("index.html", HTML),
    file!("app.css", CSS),
    file!("icon.svg", SVG),
    file!("fonts/recursive.woff2", WOFF2),
    file!("fonts/OFL.txt", TEXT),
    file!("fonts/README", TEXT),
    file!("js/theme.js", JS),
    file!("js/main.js", JS),
    file!("js/shell.js", JS),
    file!("js/api.js", JS),
    file!("js/dom.js", JS),
    file!("js/logic.js", JS),
    file!("investigation.css", CSS),
    file!("js/investigation-data.js", JS),
    file!("js/logic/investigation.js", JS),
    file!("js/views/investigation.js", JS),
    file!("probes.css", CSS),
    file!("js/logic/probes.js", JS),
    file!("js/logic/layer-plots.js", JS),
    file!("js/probe-data.js", JS),
    file!("js/views/probes.js", JS),
    file!("experts.css", CSS),
    file!("js/expert-data.js", JS),
    file!("js/expert-map.js", JS),
    file!("js/logic/experts.js", JS),
    file!("js/logic/experts-support.js", JS),
    file!("js/logic/route-view.js", JS),
    file!("js/views/experts.js", JS),
    file!("parameters.css", CSS),
    file!("js/parameter-data.js", JS),
    file!("js/logic/parameter-plots.js", JS),
    file!("js/logic/optimizer-outcome.js", JS),
    file!("js/logic/parameters.js", JS),
    file!("js/logic/parameters-optimizer.js", JS),
    file!("js/logic/parameters-reports.js", JS),
    file!("js/views/parameters-charts.js", JS),
    file!("js/views/parameters.js", JS),
    file!("recovery.css", CSS),
    file!("js/recovery-data.js", JS),
    file!("js/views/recovery.js", JS),
    file!("js/logic/recovery.js", JS),
    file!("js/logic/recovery-components.js", JS),
    file!("js/logic/recovery-legacy.js", JS),
    file!("js/logic/setup-history.js", JS),
    file!("training.css", CSS),
    file!("js/device-data.js", JS),
    file!("js/views/devices.js", JS),
    file!("js/logic/device-view.js", JS),
    file!("js/logic/devices.js", JS),
    file!("js/host-data.js", JS),
    file!("js/logic/host.js", JS),
    file!("js/logic/host-samples.js", JS),
    file!("js/logic/host-view.js", JS),
    file!("js/logic/work-rates.js", JS),
    file!("js/views/host.js", JS),
    file!("js/training-data.js", JS),
    file!("js/views/training.js", JS),
    file!("js/views/training-plots.js", JS),
    file!("js/logic/training.js", JS),
    file!("js/logic/training-inputs.js", JS),
    file!("js/logic/training-batches.js", JS),
    file!("js/logic/training-objective.js", JS),
    file!("js/logic/training-window.js", JS),
    file!("js/logic/training-plots.js", JS),
    file!("grid.css", CSS),
    file!("js/logic/grid.js", JS),
    file!("js/views/grid.js", JS),
    file!("js/grid.js", JS),
    file!("js/grid-data.js", JS),
    file!("js/logic/words.js", JS),
    file!("js/logic/kinds.js", JS),
    file!("js/logic/routes.js", JS),
    file!("js/logic/top-bar.js", JS),
    file!("js/logic/ranks.js", JS),
    file!("js/logic/rank-evidence.js", JS),
    file!("js/rank-data.js", JS),
    file!("js/logic/incidents.js", JS),
    file!("js/logic/series.js", JS),
    file!("js/logic/reports.js", JS),
    file!("js/logic/ribbon.js", JS),
    file!("js/logic/verdict.js", JS),
    file!("js/logic/checked.js", JS),
    file!("js/logic/freshness.js", JS),
    file!("js/logic/runs.js", JS),
    file!("js/logic/heatmap-colour.js", JS),
    file!("js/logic/heatmap-layout.js", JS),
    file!("js/logic/heatmap.js", JS),
    file!("js/logic/guidance.js", JS),
    file!("js/logic/setup.js", JS),
    file!("js/logic/status-read.js", JS),
    file!("js/ribbon.js", JS),
    file!("js/chart.js", JS),
    file!("js/selection.js", JS),
    file!("js/views/inspection.js", JS),
    file!("js/logic/selection.js", JS),
    file!("js/heatmap.js", JS),
    file!("js/logic/calculations.js", JS),
    file!("js/logic/model-calculations.js", JS),
    file!("js/logic/catalog.js", JS),
    file!("js/catalog-data.js", JS),
    file!("js/views/catalog.js", JS),
    file!("js/run-data.js", JS),
    file!("js/views/common.js", JS),
    file!("js/views/index.js", JS),
    file!("js/views/runs.js", JS),
    file!("js/views/run.js", JS),
    file!("js/views/overview.js", JS),
    file!("js/logic/overview-report.js", JS),
    file!("js/logic/register.js", JS),
    file!("js/logic/families.js", JS),
    file!("js/logic/distributed-detail.js", JS),
    file!("js/logic/skip-history.js", JS),
    file!("js/views/skip-history.js", JS),
    file!("js/logic/model-detail.js", JS),
    file!("js/views/model-detail.js", JS),
    file!("js/logic/device-detail.js", JS),
    file!("js/views/device-detail.js", JS),
    file!("js/related-data.js", JS),
    file!("js/logic/related.js", JS),
    file!("js/logic/related-label.js", JS),
    file!("js/views/related-detail.js", JS),
    file!("js/views/register.js", JS),
    file!("register.css", CSS),
    file!("js/views/incident.js", JS),
    file!("js/views/ranks.js", JS),
    file!("js/local.js", JS),
    file!("js/logic/local-devices.js", JS),
    file!("js/logic/local-json.js", JS),
    file!("js/logic/local-operations.js", JS),
    file!("js/logic/service-health.js", JS),
    file!("js/logic/local-report.js", JS),
    file!("js/logic/capture-checks.js", JS),
    file!("js/logic/capture.js", JS),
    file!("js/logic/local-research.js", JS),
    file!("js/logic/resource-rates.js", JS),
    file!("js/logic/evaluations.js", JS),
    file!("js/logic/evaluation-tables.js", JS),
    file!("js/logic/local-traces.js", JS),
    file!("js/logic/trace-tables.js", JS),
    file!("js/logic/local.js", JS),
    file!("js/views/local.js", JS),
    file!("local.css", CSS),
    file!("vendor/uPlot.iife.min.js", JS),
    file!("vendor/uPlot.min.css", CSS),
    file!("vendor/LICENSE", TEXT),
    file!("vendor/README", TEXT),
];

/// The file a request's path names: `/` is `index.html`, `/ui/<name>` the file of that exact name.
pub fn file_for(path: &str) -> Option<&'static File> {
    let name = if path == "/" {
        "index.html"
    } else {
        path.strip_prefix("/ui/")?
    };
    FILES.iter().find(|file| file.name == name)
}

/// Whether a path is the page's: `/` or under `/ui/`, served or not.
pub fn is_page_path(path: &str) -> bool {
    path == "/" || path.starts_with("/ui/")
}

/// A file's entity tag, quoted: FNV-1a over its bytes, as 16 hex digits, computed once a file.
pub fn etag(file: &File) -> &'static str {
    static TAGS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let tags = TAGS.get_or_init(|| {
        FILES
            .iter()
            .map(|file| {
                let mut hash = fnv::FnvHasher::default();
                std::hash::Hasher::write(&mut hash, file.bytes);
                format!("\"{:016x}\"", std::hash::Hasher::finish(&hash))
            })
            .collect()
    });
    FILES
        .iter()
        .position(|known| std::ptr::eq(known, file))
        .map_or("\"\"", |at| tags[at].as_str())
}

/// Whether an `If-None-Match` value names `tag` (or is `*`).
pub fn matches(if_none_match: &str, tag: &str) -> bool {
    if_none_match
        .split(',')
        .map(|one| one.trim().trim_start_matches("W/"))
        .any(|one| one == tag || one == "*")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_root_is_the_index_and_other_files_are_under_ui_by_exact_name() {
        assert_eq!(file_for("/").map(|file| file.name), Some("index.html"));
        assert_eq!(file_for("/ui/app.css").map(|file| file.name), Some("app.css"));
        assert!(file_for("/ui/../index.html").is_none());
        assert!(file_for("/ui/%61pp.css").is_none());
        assert!(file_for("/app.css").is_none());
        assert!(file_for("/ui/").is_none());
    }

    #[test]
    fn a_tag_is_quoted_and_matched_weak_or_strong() {
        let tag = etag(&FILES[0]);
        assert!(tag.starts_with('"') && tag.ends_with('"') && tag.len() == 18, "{tag}");
        assert!(matches(&format!("W/{tag}"), tag));
        assert!(matches(&format!("\"x\", {tag}"), tag));
        assert!(matches("*", tag));
        assert!(!matches("\"0\"", tag));
    }
}
