//! A stream that goes on with another file (another `source_id`) before the first is acknowledged, which only a client
//! written by hand does: an offset it is told is an offset of the file whose batches it covers, in the order the files
//! were sent. Until Dec 22, 2026 the stream was owed one offset, the highest of both files', told as the second's: a
//! second file of 200 bytes was acknowledged at 1,000, its offset was kept as told of that file, and a batch of it
//! refused later on another stream was then named as an empty range, which its sender cannot confirm.

use std::time::Duration;

use serde_json::Value;

use super::review5::client;
use super::support::*;

/// `n` lines of a file whose first line, and so its `source_id`, is step `first`'s.
fn file(first: i64, n: i64) -> Source {
    Source::plain((first..first + n).map(|at| step(at, 0.5)).collect())
}

fn offsets(replies: &[Value]) -> Vec<i64> {
    replies
        .iter()
        .map(|reply| reply["end_byte_offset"].as_i64().unwrap())
        .collect()
}

/// What a refusal names: the offset the stream was told, and the bytes refused.
fn named(reply: &Value) -> [Option<i64>; 3] {
    [
        reply["end_byte_offset"].as_i64(),
        reply["refused"]["start_byte_offset"].as_i64(),
        reply["refused"]["end_byte_offset"].as_i64(),
    ]
}

#[tokio::test]
async fn a_stream_that_goes_on_with_a_second_file_is_told_offsets_of_that_file() {
    let dir = tempfile::tempdir().unwrap();
    let server = crate::lane_aa3_support::start_with(dir.path(), held_config()).await;
    let (one, two) = (file(0, 10), file(10, 6));
    let mut put = open(&server, true).await;
    one.send(&mut put, 0, 10).await;
    two.send(&mut put, 0, 2).await;
    let replies = finish(put).await;
    assert_eq!(
        offsets(&replies),
        [one.starts[10], two.starts[2]],
        "the second file has {} bytes",
        two.starts[2]
    );
    assert_eq!(summed(&replies), [12, 0, 0, 0, 0, 0], "{replies:?}");
    // A batch of the second file refused on another stream is named as the bytes it is.
    let mut later = client(&server.address).await;
    later.send_untiled(&two, 2, 4).await;
    let reply = later.next(Duration::from_secs(20)).await.unwrap().unwrap();
    assert_eq!(
        named(&reply),
        [Some(0), Some(two.starts[2]), Some(two.starts[5])],
        "{reply}"
    );
}

/// The files in turn, with nothing stored between: each run of batches of one file is told its own end, the last told is
/// the file sent last, and a refusal on the same stream is named from what the stream was told of the refused file.
#[tokio::test]
async fn files_sent_in_turn_are_told_in_turn_and_a_refusal_is_of_its_own_file() {
    let dir = tempfile::tempdir().unwrap();
    let server = crate::lane_aa3_support::start_with(dir.path(), held_config()).await;
    let (one, two) = (file(0, 10), file(100, 10));
    let mut put = client(&server.address).await;
    put.send(&one, 0, 6).await;
    put.send(&two, 0, 1).await;
    put.send(&two, 1, 2).await;
    put.send_untiled(&two, 2, 4).await;
    let mut replies = Vec::new();
    while replies
        .last()
        .is_none_or(|reply: &Value| reply.get("refused").is_none())
    {
        replies.push(put.next(Duration::from_secs(20)).await.unwrap().unwrap());
    }
    let refusal = replies.pop().unwrap();
    assert_eq!(offsets(&replies), [one.starts[6], two.starts[2]]);
    assert_eq!(
        named(&refusal),
        [Some(two.starts[2]), Some(two.starts[2]), Some(two.starts[5])],
        "{refusal}"
    );
}

/// Both files told, one after the other, the second's offset below the first's: a refusal is named from the second's.
#[tokio::test]
async fn a_refusal_after_both_files_were_told_is_named_from_the_second() {
    let dir = tempfile::tempdir().unwrap();
    let server = crate::lane_aa3_support::start(dir.path()).await;
    let (one, two) = (file(0, 10), file(100, 10));
    let mut put = client(&server.address).await;
    for (source, lines) in [(&one, 6), (&two, 2)] {
        put.send(source, 0, lines).await;
        let told = put.next(Duration::from_secs(20)).await.unwrap().unwrap();
        assert_eq!(told["end_byte_offset"].as_i64(), Some(source.starts[lines]));
    }
    put.send_untiled(&two, 2, 4).await;
    let refusal = put.next(Duration::from_secs(20)).await.unwrap().unwrap();
    assert_eq!(
        named(&refusal),
        [Some(two.starts[2]), Some(two.starts[2]), Some(two.starts[5])],
        "{refusal}"
    );
}

/// The first file again, after the second was told: a refusal is named from what this stream was told of the first,
/// whether that was before the second was sent or with it, and not from what another stream was told of the same file.
#[tokio::test]
async fn a_refusal_of_the_first_file_after_the_second_was_told_is_named_from_the_first() {
    for told_first in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let server = match told_first {
            true => crate::lane_aa3_support::start(dir.path()).await,
            false => crate::lane_aa3_support::start_with(dir.path(), held_config()).await,
        };
        let (one, two) = (file(0, 10), file(100, 10));
        let mut put = client(&server.address).await;
        for (source, lines) in [(&one, 6), (&two, 2)] {
            put.send(source, 0, lines).await;
            if told_first {
                let told = put.next(Duration::from_secs(20)).await.unwrap().unwrap();
                assert_eq!(told["end_byte_offset"].as_i64(), Some(source.starts[lines]));
            }
        }
        if told_first {
            let mut copy = client(&server.address).await;
            copy.send(&one, 0, 7).await;
            let told = copy.next(Duration::from_secs(20)).await.unwrap().unwrap();
            assert_eq!(told["end_byte_offset"].as_i64(), Some(one.starts[7]));
        }
        put.send_untiled(&one, 6, 8).await;
        let refusal = loop {
            let reply = put.next(Duration::from_secs(20)).await.unwrap().unwrap();
            if reply.get("refused").is_some() {
                break reply;
            }
        };
        assert_eq!(
            named(&refusal),
            [Some(one.starts[6]), Some(one.starts[6]), Some(one.starts[9])],
            "told_first {told_first}: {refusal}"
        );
    }
}

/// The first batch of a second file refused, after the stream was told of the first: the server says nothing was told
/// of the second.
#[tokio::test]
async fn a_second_file_refused_at_once_is_not_named_from_the_first() {
    let dir = tempfile::tempdir().unwrap();
    let server = crate::lane_aa3_support::start(dir.path()).await;
    let (one, two) = (file(0, 10), file(100, 10));
    let mut put = client(&server.address).await;
    put.send(&one, 0, 2).await;
    let told = put.next(Duration::from_secs(20)).await.unwrap().unwrap();
    assert_eq!(told["end_byte_offset"].as_i64(), Some(one.starts[2]));
    put.send_untiled(&two, 0, 4).await;
    let refusal = put.next(Duration::from_secs(20)).await.unwrap().unwrap();
    assert_eq!(named(&refusal), [Some(0), Some(0), Some(two.starts[5])], "{refusal}");
}

/// A stream that names a new file in each batch is told of them as it goes: what it is owed does not grow with the
/// batches it sends while a rank's rows wait.
#[tokio::test]
async fn a_stream_of_many_files_is_told_before_its_rows_are_due() {
    let dir = tempfile::tempdir().unwrap();
    let server = crate::lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut put = client(&server.address).await;
    for at in 0..40 {
        put.send(&file(at, 1), 0, 1).await;
    }
    let told = put.next(Duration::from_secs(20)).await;
    assert!(
        told.is_some_and(|reply| reply.is_ok()),
        "nothing told of 40 files while the stream is open"
    );
}

#[tokio::test]
async fn a_flush_tells_interleaved_streams_their_own_offsets_and_counts() {
    let dir = tempfile::tempdir().unwrap();
    let server = crate::lane_aa3_support::start_with(dir.path(), held_config()).await;
    let mut streams = Vec::new();
    for _ in 0..6 {
        streams.push((open(&server, true).await, Vec::new()));
    }
    let mut step = 0;
    for first in [true, false] {
        for (index, (put, ends)) in streams.iter_mut().enumerate() {
            let rows = if first { index + 2 } else { 1 };
            let source = file(step, rows as i64);
            source.send(put, 0, rows).await;
            ends.push(source.starts[rows]);
            step += rows as i64;
            tokio::time::timeout(Duration::from_secs(20), async {
                while server.ingest.held(RUN, 0).is_none_or(|held| held.last_step != step - 1) {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
        }
    }
    for (index, (put, ends)) in streams.into_iter().enumerate() {
        let replies = finish(put).await;
        assert_eq!(offsets(&replies), ends);
        assert_eq!(verdicts(&replies[0]), [index as u64 + 3, 0, 0, 0, 0, 0]);
        assert_eq!(verdicts(&replies[1]), [0; 6]);
        assert!(replies.iter().all(|reply| reply["ledger"] == 1));
    }
}
