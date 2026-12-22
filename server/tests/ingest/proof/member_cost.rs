//! What the receipts of a gzip member's lines cost: a time that grows with the number of lines, as a plain file's do,
//! and not with its square. Until Dec 22, 2026 each line's receipt collected, sorted and looked through every line
//! received of the source, so a records file compressed whole (one member) took minutes: 4.65 s of processor time for
//! 8,000 lines and 19.33 s for 16,000 on a debug build (an Apple M1 Pro, Dec 2026), and the rank's other rows waited.

use std::time::Instant;

use serde_json::json;
use tensorquill_server::proof::{hex, sha256, Place};

use super::support::*;
use crate::lane_aa3_support::{start_with, stored_steps};

/// How the lines of a source are held.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// Each line on its own, as in a plain file: the control.
    Plain,
    /// All of them in one gzip member.
    OneMember,
    /// In members of 50 lines of which the last is skipped, so no member is ever received whole.
    MembersInPart,
}

/// The seconds from sending `lines` rows (a multiple of 49) as one batch to the end of the stream, their part and
/// receipts stored.
async fn takes(shape: Shape, lines: usize) -> f64 {
    let dir = tempfile::tempdir().unwrap();
    let server = start_with(dir.path(), held_config()).await;
    let place = |line: usize| {
        let (start, end, line, lines) = match shape {
            Shape::Plain => (10 * line, 10 * (line + 1), 0, 1),
            Shape::OneMember => (0, 10 * lines, line, lines),
            Shape::MembersInPart => (500 * (line / 49), 500 * (line / 49 + 1), line % 49, 50),
        };
        Place {
            start: start as i64,
            end: end as i64,
            line: line as i32,
            lines: lines as i32,
        }
    };
    let rows: Vec<Row> = (0..lines)
        .map(|line| {
            let rec = step(line as i64, 0.5);
            Row {
                hash: Some(sha256(&rec.line())),
                place: Some(place(line)),
                rec,
            }
        })
        .collect();
    let end = place(lines - 1).end;
    let batch = batch(&rows);
    let skipped: Vec<[usize; 3]> = match shape {
        Shape::MembersInPart => (0..lines / 49).map(|n| [500 * n, 500 * (n + 1), 49]).collect(),
        Shape::Plain | Shape::OneMember => Vec::new(),
    };
    let metadata = v3_metadata(0, end, &hex(&sha256(b"a source")), json!(skipped));
    let mut put = open(&server, true).await;
    let begun = Instant::now();
    put.send_meta(batch, &metadata).await;
    let replies = finish(put).await;
    let took = begun.elapsed().as_secs_f64();
    assert_eq!(replies.last().unwrap()["end_byte_offset"], end, "{shape:?}");
    assert_eq!(summed(&replies)[0], lines as u64, "{shape:?}");
    assert_eq!(stored_steps(dir.path(), RUN, 0).len(), lines, "{shape:?}");
    took
}

/// Eight times the lines cost about seven times the time in every shape; until Dec 22, 2026, 70 times in one member and 32 in
/// members received in part. The bound, 20, is far from both, and each figure is the least of three runs, so a busy
/// machine does not decide it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_cost_of_a_members_lines_grows_with_their_number_and_not_its_square() {
    let mut grew = Vec::new();
    for shape in [Shape::Plain, Shape::OneMember, Shape::MembersInPart] {
        let mut least = [f64::MAX; 2];
        for _ in 0..3 {
            for (at, lines) in [1_470, 11_760].into_iter().enumerate() {
                least[at] = least[at].min(takes(shape, lines).await);
            }
        }
        let [few, many] = least;
        println!("{shape:?}: 1,470 lines {few:.3} s, 11,760 lines {many:.3} s");
        grew.push((shape, many / few));
    }
    assert!(
        grew.iter().all(|(_, times)| *times < 20.0),
        "eight times the lines took so many times the time: {grew:.1?}"
    );
}
