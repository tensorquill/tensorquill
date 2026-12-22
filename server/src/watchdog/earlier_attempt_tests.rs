//! What an earlier attempt of a job started again leaves alone: the rank the newer attempt owns.

use serde_json::{json, Value};

use super::test_support::{at, config, key, RUN};
use super::*;

fn status(dog: &Watchdog, now: Instant) -> Value {
    dog.statuses(now, true)[RUN].clone()
}

fn closed() -> StreamClose {
    StreamClose::Clean(Some(RankEnd::closed("closed", None)))
}

/// A rank whose attempt 100 stored a batch and was taken over by attempt 200, which stored one at 10 s.
fn started_again(t0: Instant) -> Watchdog {
    let dog = Watchdog::new(config());
    assert!(dog.attempt_seen(&key(0), 100, t0));
    assert!(dog.attempt_seen(&key(0), 200, at(t0, 5)));
    dog.stream_opened(&key(0), at(t0, 5));
    dog.batch(&key(0), 200, Some(9), Some(1), at(t0, 10));
    dog
}

/// Streams of attempt 100, `together` of them open at once, whose first batches then name it.
fn earlier_streams(dog: &Watchdog, together: usize, now: Instant) {
    for _ in 0..together {
        dog.stream_opened(&key(0), now);
    }
    assert!(!dog.attempt_seen(&key(0), 100, now));
    for _ in 0..together {
        dog.stream_superseded(&key(0), now);
    }
}

#[test]
fn an_earlier_attempts_stream_leaves_a_finished_rank_finished() {
    for together in [1, 2] {
        let t0 = Instant::now();
        let dog = started_again(t0);
        dog.stream_closed(&key(0), closed(), at(t0, 11));
        earlier_streams(&dog, together, at(t0, 100));
        for seconds in [101, 1000] {
            let status = status(&dog, at(t0, seconds));
            let rank = &status["ranks"][0];
            assert_eq!(
                (&status["summary"], &rank["state"], &rank["ended"]["state"]),
                (&json!("finished"), &json!("finished"), &json!("closed")),
                "{together} streams of attempt 100 came and went, at {seconds} s"
            );
        }
        assert!(dog.open_with_no_stream().is_empty());
    }
}

/// A rank that was lost is not given a new wait, and the run is given up when it would have been.
#[test]
fn an_earlier_attempts_stream_leaves_a_lost_rank_s_clocks_alone() {
    let t0 = Instant::now();
    let dog = started_again(t0);
    dog.stream_closed(&key(0), StreamClose::Dropped, at(t0, 11));
    earlier_streams(&dog, 1, at(t0, 300));
    let rank = &status(&dog, at(t0, 301))["ranks"][0];
    assert_eq!(
        (&rank["state"], &rank["severity"]),
        (&json!("lost"), &json!("critical"))
    );
    assert_eq!(status(&dog, at(t0, 6010))["abandoned"], false);
    assert_eq!(status(&dog, at(t0, 6011))["abandoned"], true);
}

/// What the rank was before a stream opened is put back for that stream alone: not over an end the owner's own stream
/// or its folder gave meanwhile, nor over the owner's drop, nor once a newer attempt owns the rank.
#[test]
fn what_the_owner_did_while_an_earlier_attempts_stream_was_open_stands() {
    let t0 = Instant::now();
    let dropped = || {
        let dog = started_again(t0);
        dog.stream_closed(&key(0), StreamClose::Dropped, at(t0, 11));
        dog.stream_opened(&key(0), at(t0, 20));
        dog
    };
    let state = |dog: &Watchdog, seconds: u64| status(dog, at(t0, seconds))["ranks"][0]["state"].clone();

    let dog = dropped();
    dog.stream_opened(&key(0), at(t0, 21));
    dog.stream_closed(&key(0), closed(), at(t0, 22));
    dog.stream_superseded(&key(0), at(t0, 23));
    assert_eq!(state(&dog, 24), "finished", "the owner's end came on its own stream");

    let dog = dropped();
    assert!(dog.folder_end(&key(0), Some(RankEnd::closed("closed", None)), Some(200), at(t0, 22)));
    dog.stream_superseded(&key(0), at(t0, 23));
    assert_eq!(state(&dog, 24), "finished", "the owner's end came from its folder");

    let dog = started_again(t0);
    dog.stream_closed(&key(0), closed(), at(t0, 11));
    dog.stream_opened(&key(0), at(t0, 20));
    dog.stream_opened(&key(0), at(t0, 21));
    dog.batch(&key(0), 200, Some(19), Some(1), at(t0, 22));
    dog.stream_closed(&key(0), StreamClose::Dropped, at(t0, 23));
    dog.stream_superseded(&key(0), at(t0, 24));
    assert_eq!(
        state(&dog, 25),
        "reconnecting",
        "the owner came back and its stream dropped"
    );

    let dog = started_again(t0);
    dog.stream_closed(&key(0), closed(), at(t0, 11));
    dog.stream_opened(&key(0), at(t0, 20));
    assert!(dog.attempt_seen(&key(0), 300, at(t0, 21)));
    dog.stream_superseded(&key(0), at(t0, 21));
    let rank = status(&dog, at(t0, 22))["ranks"][0].clone();
    assert_eq!(
        (&rank["attempt"], &rank["state"]),
        (&json!(300), &json!("reconnecting"))
    );
    assert!(rank.get("ended").is_none(), "{rank}");
}
