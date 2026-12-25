//! What an earlier attempt of a job started again leaves alone: the rank the newer attempt owns, the world size the run
//! is judged by, and the ranks the run is expected to have.

use serde_json::{json, Value};

use super::test_support::{at, config, key, RUN};
use super::*;
use crate::storage::{AttemptEntry, PlacedBy};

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

/// The owner reconnected after an outage and closed over its second connection, while its first is still counted: the
/// rank is finished again when the earlier attempt's stream has gone, whether the first connection ends after that or
/// before that stream's first batch names its attempt.
#[test]
fn an_earlier_attempts_stream_leaves_a_rank_finished_whose_first_connection_is_still_counted() {
    let t0 = Instant::now();
    let finished = || {
        let dog = started_again(t0);
        dog.stream_opened(&key(0), at(t0, 11));
        dog.stream_closed(&key(0), closed(), at(t0, 12));
        dog.owner_streams(&key(0), 1);
        dog
    };
    let read = |dog: &Watchdog, seconds: u64| {
        let rank = status(dog, at(t0, seconds))["ranks"][0].clone();
        json!([rank["state"], rank["ended"]["state"]])
    };
    let expected = json!(["finished", "closed"]);
    for together in [1, 2] {
        let dog = finished();
        assert_eq!(read(&dog, 13), expected);
        earlier_streams(&dog, together, at(t0, 20));
        let after = read(&dog, 21);
        dog.stream_closed(&key(0), StreamClose::Dropped, at(t0, 30));
        assert_eq!(
            (after, read(&dog, 31), read(&dog, 1000)),
            (expected.clone(), expected.clone(), expected.clone()),
            "{together} streams of attempt 100 came and went"
        );
    }

    let dog = finished();
    dog.stream_opened(&key(0), at(t0, 20));
    dog.stream_closed(&key(0), StreamClose::Dropped, at(t0, 21));
    assert!(!dog.attempt_seen(&key(0), 100, at(t0, 22)));
    dog.stream_superseded(&key(0), at(t0, 22));
    assert_eq!((read(&dog, 23), read(&dog, 1000)), (expected.clone(), expected));
}

/// Attempt 100's stream was open, its attempt not named yet, when the owner closed. It names it once the owner, or a job
/// started after it, has a stream open again: that stream is the rank's, whether its first batch came before or after.
#[test]
fn an_earlier_attempts_stream_open_since_before_the_end_leaves_the_rank_that_came_back_open() {
    for (comes_back, first_batch) in [(200, 21), (200, 23), (300, 21), (300, 23)] {
        let t0 = Instant::now();
        let dog = started_again(t0);
        dog.stream_opened(&key(0), at(t0, 11));
        dog.stream_closed(&key(0), closed(), at(t0, 12));
        dog.stream_opened(&key(0), at(t0, 20));
        let mut read = Vec::new();
        for second in 21..=24 {
            if second == first_batch {
                assert!(dog.attempt_seen(&key(0), comes_back, at(t0, second)));
                dog.batch(&key(0), comes_back, Some(10), Some(1), at(t0, second));
            }
            if second == 22 {
                assert!(!dog.attempt_seen(&key(0), 100, at(t0, 22)));
                dog.stream_superseded(&key(0), at(t0, 22));
            }
            if second == 24 {
                dog.stream_closed(&key(0), StreamClose::Dropped, at(t0, 24));
            }
            let rank = status(&dog, at(t0, second))["ranks"][0].clone();
            read.push(json!([rank["state"], rank["ended"]]));
        }
        read.push(status(&dog, at(t0, 1000))["ranks"][0]["state"].clone());
        assert_eq!(
            json!(read),
            json!([
                ["active", null],
                ["active", null],
                ["active", null],
                ["reconnecting", null],
                "lost"
            ]),
            "attempt {comes_back} came back at 20 s, its first batch at {first_batch} s"
        );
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
    dog.stream_opened(&key(0), at(t0, 11));
    dog.stream_closed(&key(0), closed(), at(t0, 12));
    dog.owner_streams(&key(0), 1);
    dog.stream_opened(&key(0), at(t0, 20));
    dog.stream_opened(&key(0), at(t0, 21));
    dog.batch(&key(0), 200, Some(19), Some(1), at(t0, 22));
    dog.stream_superseded(&key(0), at(t0, 23));
    assert_eq!(
        state(&dog, 24),
        "active",
        "the owner came back while its first connection was counted"
    );
    dog.stream_closed(&key(0), StreamClose::Dropped, at(t0, 25));
    dog.stream_closed(&key(0), StreamClose::Dropped, at(t0, 26));
    assert_eq!(state(&dog, 27), "reconnecting", "both of the owner's streams dropped");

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

/// A batch of attempt 100 is told as attempt 100's when it brings steps no newer attempt has taken over, and as the
/// owner's with no step of its own otherwise (`Taken::attempt`): neither says how many ranks the job has.
#[test]
fn an_earlier_attempts_late_batch_does_not_change_the_world_size() {
    for told_for in [100, 200] {
        let t0 = Instant::now();
        let dog = Watchdog::new(config());
        for rank in 0..2 {
            dog.stream_opened(&key(rank), t0);
            assert!(dog.attempt_seen(&key(rank), 200, t0));
            dog.batch(&key(rank), 200, Some(9), Some(2), at(t0, 1));
        }
        dog.batch(&key(0), told_for, (told_for == 100).then_some(4), Some(8), at(t0, 3));
        let after = status(&dog, at(t0, 61));
        assert_eq!(after["ranks"][0]["attempt"], 200);
        assert_eq!(
            (&after["world_size"], &after["missing_ranks"]),
            (&json!(2), &json!([])),
            "told for attempt {told_for}: the run is judged by the world size of attempt 100, which owns no rank"
        );
    }
}

/// The owner's first question of what is stored says how many ranks there are before any step of it is stored.
#[test]
fn the_world_size_is_known_before_the_first_step_is_stored() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config());
    dog.stream_opened(&key(0), t0);
    assert!(dog.attempt_seen(&key(0), 200, t0));
    dog.batch(&key(0), 200, None, Some(3), at(t0, 1));
    let status = status(&dog, at(t0, 61));
    assert_eq!(
        (&status["world_size"], &status["missing_ranks"]),
        (&json!(3), &json!([1, 2]))
    );
}

/// Attempt `attempt` of `rank` is claimed at `now`, first seen at `seen_ms` by the clock of the store's order.
fn claimed(dog: &Watchdog, rank: i32, attempt: i64, seen_ms: i64, now: Instant) {
    let mut order = dog.order(&key(rank));
    order.entries.push(AttemptEntry {
        attempt,
        by: PlacedBy::Claim,
        first_seen_ms: seen_ms,
    });
    order.on_disk = true;
    dog.set_order(&key(rank), order, now);
    assert!(dog.attempt_seen(&key(rank), attempt, now));
}

/// The same, and its stream stores a step and says that its job has `world` ranks.
fn steps(dog: &Watchdog, rank: i32, attempt: i64, seen_ms: i64, world: Option<i32>, now: Instant) {
    claimed(dog, rank, attempt, seen_ms, now);
    dog.stream_opened(&key(rank), now);
    dog.batch(&key(rank), attempt, Some(9), world, now);
}

/// Four ranks of attempt 100 that say `world`, all dropped at 10 s.
fn killed_job_of_four(t0: Instant, world: Option<i32>) -> Watchdog {
    let dog = Watchdog::new(config());
    for rank in 0..4 {
        steps(&dog, rank, 100, 1_000 + i64::from(rank), world, at(t0, 1));
        dog.stream_ended(&key(rank), false, at(t0, 10));
    }
    dog
}

fn read(status: &Value) -> Value {
    let ranks: Vec<&Value> = status["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|rank| &rank["rank"])
        .collect();
    json!([status["summary"], status["world_size"], ranks, status["missing_ranks"]])
}

#[test]
fn a_job_started_again_with_fewer_ranks_is_judged_by_its_own_world_size() {
    let t0 = Instant::now();
    let dog = killed_job_of_four(t0, Some(4));
    assert_eq!(read(&status(&dog, at(t0, 300)))[0], "stalled");
    for rank in 0..2 {
        steps(&dog, rank, 200, 9_000 + i64::from(rank), Some(2), at(t0, 300));
    }
    let training = status(&dog, at(t0, 301));
    assert_eq!(read(&training), json!(["active", 2, [0, 1], []]));
    assert_eq!(training["incidents"], json!([]));
    let again = Watchdog::new(config());
    assert_eq!(again.restore(RUN, &training, t0), Ok(true));
    assert_eq!(
        read(&status(&again, t0)),
        json!(["active", 2, [0, 1], []]),
        "after a restart"
    );
    for rank in 0..2 {
        dog.stream_ended(&key(rank), true, at(t0, 302));
    }
    assert_eq!(read(&status(&dog, at(t0, 5000))), json!(["finished", 2, [0, 1], []]));
}

/// The size is the newest attempt's as soon as one rank of it has said it: a rank of it that has only been claimed says
/// none yet. A rank of the smaller job that is not back is still expected.
#[test]
fn a_rank_of_the_newer_job_that_has_sent_nothing_yet_does_not_bring_the_old_size_back() {
    let t0 = Instant::now();
    let dog = killed_job_of_four(t0, Some(4));
    steps(&dog, 0, 200, 9_000, Some(2), at(t0, 300));
    let first = status(&dog, at(t0, 301));
    assert_eq!(
        read(&first),
        json!(["degraded", 2, [0, 1], []]),
        "rank 1 is not back yet"
    );
    claimed(&dog, 1, 201, 9_001, at(t0, 302));
    assert_eq!(read(&status(&dog, at(t0, 303))), json!(["active", 2, [0, 1], []]));
}

/// A rank past the newest attempt's size is left out only as one of an earlier, larger job, which the size its own
/// attempt said shows: not when the newest attempt declares no size, nor when the rank said one that does not cover it
/// (four processes that share no process group each say one), nor when it has said none.
#[test]
fn ranks_past_a_world_size_that_says_nothing_of_them_are_still_judged() {
    let t0 = Instant::now();
    let dog = killed_job_of_four(t0, Some(4));
    for rank in 0..2 {
        steps(&dog, rank, 200, 9_000 + i64::from(rank), None, at(t0, 300));
    }
    assert_eq!(
        read(&status(&dog, at(t0, 301))),
        json!(["degraded", 4, [0, 1, 2, 3], []]),
        "the newest attempt declares no world size"
    );

    let dog = Watchdog::new(config());
    for rank in 0..4 {
        steps(&dog, rank, 100, 2_000 - i64::from(rank), Some(1), at(t0, 1));
    }
    dog.stream_ended(&key(3), false, at(t0, 10));
    assert_eq!(
        read(&status(&dog, at(t0, 30))),
        json!(["active", 1, [0, 1, 2, 3], []]),
        "each rank says a world of one"
    );

    let dog = Watchdog::new(config());
    for rank in 0..2 {
        steps(&dog, rank, 100, 1_000 + i64::from(rank), Some(2), at(t0, 1));
    }
    claimed(&dog, 3, 200, 9_000, at(t0, 20));
    assert_eq!(
        read(&status(&dog, at(t0, 30)))[2],
        json!([0, 1, 3]),
        "rank 3 is the first of a larger job, and has only beaten"
    );
}

/// When the sessions of a job killed and started again ten minutes later began, by rank: an attempt's number is the time
/// its session began, in Unix milliseconds, and the ranks of one job begin within a few milliseconds, in any order.
const FIRST: [i64; 4] = [
    1_797_900_000_000,
    1_797_900_000_003,
    1_797_900_000_001,
    1_797_900_000_002,
];
const SECOND: [i64; 4] = [
    1_797_900_600_000,
    1_797_900_600_002,
    1_797_900_599_997,
    1_797_900_599_999,
];
/// An hour after the second: when the files of both were read.
const READ: i64 = 1_797_904_200_000;

/// The files of a job of four, killed, and of the job started again under its run ID, whose first `again` ranks closed,
/// all read at 1 s, rank by rank in `ranks`. The folder holds one run manifest, the newer job's, so every rank's batches
/// say its `world`.
fn read_after_both(t0: Instant, ranks: [i32; 4], world: i32, again: i32) -> Watchdog {
    let dog = Watchdog::new(config());
    for (place, rank) in (0i64..).zip(ranks) {
        let seen = READ + 10 * place;
        let of = usize::try_from(rank).unwrap();
        steps(&dog, rank, FIRST[of], seen, Some(world), at(t0, 1));
        dog.stream_ended(&key(rank), false, at(t0, 1));
        if rank < again {
            steps(&dog, rank, SECOND[of], seen + 1, Some(world), at(t0, 1));
            dog.stream_ended(&key(rank), true, at(t0, 2));
        }
    }
    dog
}

/// The old ranks past the newer job's size say that size themselves then, which does not cover them.
#[test]
fn a_smaller_job_read_only_after_both_have_ended_is_judged_by_its_own_world_size() {
    let t0 = Instant::now();
    for ranks in [[0, 1, 2, 3], [3, 2, 1, 0]] {
        let dog = read_after_both(t0, ranks, 2, 2);
        let found = status(&dog, at(t0, 1000));
        assert_eq!(
            read(&found),
            json!(["finished", 2, [0, 1], []]),
            "ranks read in the order {ranks:?}"
        );
        assert_eq!(found["incidents"], json!([]));
    }
    let dog = read_after_both(t0, [0, 1, 2, 3], 2, 1);
    assert_eq!(
        read(&status(&dog, at(t0, 1000))),
        json!(["stalled", 2, [0, 1], []]),
        "rank 1 left no record of the newer job, which waits for it"
    );
}

/// The server is started again while the smaller job trains, and has read the order of attempts of every rank: it hears of
/// an old rank by its beat file, or by its file sent again; or it was stopped when it had read only the old rows, so its
/// last status names the old ranks, with the newer job's size.
#[test]
fn a_rank_of_the_larger_job_heard_of_after_a_restart_is_still_left_out() {
    let t0 = Instant::now();
    let dog = read_after_both(t0, [0, 1, 2, 3], 2, 0);
    let old_rows = status(&dog, at(t0, 2));
    assert_eq!(read(&old_rows)[2], json!([0, 1, 2, 3]));
    for (rank, attempt) in (0..2).zip(SECOND) {
        steps(&dog, rank, attempt, READ + 5, Some(2), at(t0, 3));
    }
    let training = status(&dog, at(t0, 4));
    assert_eq!(read(&training), json!(["active", 2, [0, 1], []]));
    let started_again = |from: &Value| {
        let again = Watchdog::new(config());
        assert_eq!(again.restore(RUN, from, at(t0, 5)), Ok(true));
        for rank in 0..4 {
            again.load_order(&key(rank), dog.order(&key(rank)), at(t0, 5));
        }
        again
    };

    let again = started_again(&training);
    assert!(again.attempt_seen(&key(3), FIRST[3], at(t0, 5)));
    assert_eq!(read(&status(&again, at(t0, 6))), json!(["active", 2, [0, 1], []]));
    again.stream_opened(&key(3), at(t0, 6));
    again.batch(&key(3), FIRST[3], None, Some(2), at(t0, 6));
    again.stream_ended(&key(3), false, at(t0, 7));
    assert_eq!(read(&status(&again, at(t0, 8))), json!(["active", 2, [0, 1], []]));

    let again = started_again(&old_rows);
    for (rank, attempt) in (0..2).zip(SECOND) {
        again.stream_opened(&key(rank), at(t0, 5));
        again.batch(&key(rank), attempt, Some(19), Some(2), at(t0, 6));
    }
    assert_eq!(read(&status(&again, at(t0, 8))), json!(["active", 2, [0, 1], []]));
}

/// The finished run, let go of or found so at a start, when the file of a rank only the larger job had is sent again: the
/// orders of the ranks its status names have not been read then.
#[test]
fn an_old_ranks_file_sent_again_leaves_the_finished_smaller_job_finished() {
    let t0 = Instant::now();
    let dog = read_after_both(t0, [0, 1, 2, 3], 2, 2);
    let mut settled = status(&dog, at(t0, 3));
    assert_eq!(read(&settled), json!(["finished", 2, [0, 1], []]));
    settled["written_at_ms"] = json!(READ + 1_000);
    let again = Watchdog::new(config());
    again.take_up(RUN, &settled, true, Some(3), at(t0, 400));
    again.load_order(&key(3), dog.order(&key(3)), at(t0, 400));
    again.stream_opened(&key(3), at(t0, 400));
    again.batch(&key(3), FIRST[3], None, Some(2), at(t0, 400));
    again.stream_ended(&key(3), false, at(t0, 401));
    assert_eq!(read(&status(&again, at(t0, 1000))), json!(["finished", 2, [0, 1], []]));
}

/// The server watched the larger job and had not read the last lines of its ranks 2 and 3 when it was killed, or was itself
/// stopped then. They are read once the folder holds the smaller job's run manifest, so their batch says its size.
#[test]
fn the_last_rows_of_a_rank_of_the_larger_job_do_not_take_back_the_size_it_said() {
    let t0 = Instant::now();
    let killed = Watchdog::new(config());
    for (rank, attempt) in (0..4).zip(FIRST) {
        steps(&killed, rank, attempt, attempt + 2_000, Some(4), at(t0, 1));
        killed.stream_ended(&key(rank), false, at(t0, 10));
    }
    let again = Watchdog::new(config());
    assert_eq!(again.restore(RUN, &status(&killed, at(t0, 11)), at(t0, 12)), Ok(true));
    for rank in 0..4 {
        again.load_order(&key(rank), killed.order(&key(rank)), at(t0, 12));
    }
    for (dog, stopped) in [(killed, false), (again, true)] {
        for (rank, attempt) in (0..4).zip(FIRST).skip(2) {
            dog.batch(&key(rank), attempt, Some(14), Some(2), at(t0, 13));
        }
        for (rank, attempt) in (0..2).zip(SECOND) {
            steps(&dog, rank, attempt, attempt + 2_000, Some(2), at(t0, 14));
        }
        assert_eq!(
            read(&status(&dog, at(t0, 15))),
            json!(["active", 2, [0, 1], []]),
            "the server was stopped in between: {stopped}"
        );
    }
}

/// Processes that share no process group each say a world of one. All of them started again, their files read after both
/// sessions, and one of them started again alone, while the server watched the others go on or before it was started:
/// every one is still judged.
#[test]
fn processes_that_each_say_a_world_of_one_are_all_judged_after_they_are_started_again() {
    let t0 = Instant::now();
    let dog = read_after_both(t0, [0, 1, 2, 3], 1, 4);
    assert_eq!(
        read(&status(&dog, at(t0, 1000))),
        json!(["finished", 1, [0, 1, 2, 3], []])
    );

    let dog = Watchdog::new(config());
    for (rank, attempt) in (0..4).zip(FIRST) {
        steps(&dog, rank, attempt, attempt + 2_000, Some(1), at(t0, 1));
    }
    steps(&dog, 0, SECOND[0], SECOND[0] + 2_000, Some(1), at(t0, 600));
    dog.stream_ended(&key(3), false, at(t0, 601));
    assert_eq!(
        read(&status(&dog, at(t0, 602))),
        json!(["degraded", 1, [0, 1, 2, 3], []]),
        "rank 0 alone was started again, and rank 3 has died"
    );

    let dog = Watchdog::new(config());
    steps(&dog, 0, FIRST[0], READ, Some(1), at(t0, 1));
    for (rank, attempt) in [(0, SECOND[0]), (1, FIRST[1]), (2, FIRST[2]), (3, FIRST[3])] {
        steps(&dog, rank, attempt, READ + 1 + i64::from(rank), Some(1), at(t0, 1));
    }
    assert_eq!(
        read(&status(&dog, at(t0, 2))),
        json!(["active", 1, [0, 1, 2, 3], []]),
        "the server was started after rank 0 alone was started again"
    );
    dog.stream_ended(&key(3), false, at(t0, 3));
    for (rank, attempt) in [(0, SECOND[0]), (1, FIRST[1]), (2, FIRST[2])] {
        dog.batch(&key(rank), attempt, Some(10), Some(1), at(t0, 300));
    }
    assert_eq!(
        read(&status(&dog, at(t0, 301))),
        json!(["degraded", 1, [0, 1, 2, 3], []]),
        "and rank 3 has died since"
    );
}

/// A job of four was started again as four processes that each say a world of one, and the server was started again when
/// their attempts were claimed and none had sent a batch: the size its status gives them is that of the job before.
#[test]
fn the_size_a_status_gives_a_new_attempt_does_not_stand_over_the_one_its_first_batch_says() {
    let t0 = Instant::now();
    for last in [0, 3] {
        let before = killed_job_of_four(t0, Some(4));
        for rank in 0..4 {
            claimed(&before, rank, 200, 9_000 + i64::from(rank == last), at(t0, 11));
        }
        let again = Watchdog::new(config());
        assert_eq!(again.restore(RUN, &status(&before, at(t0, 12)), at(t0, 13)), Ok(true));
        for rank in 0..4 {
            again.load_order(&key(rank), before.order(&key(rank)), at(t0, 13));
            again.stream_opened(&key(rank), at(t0, 13));
        }
        for rank in 0..4 {
            again.batch(&key(rank), 200, Some(9), Some(1), at(t0, 14));
            if rank == 0 || rank == 3 {
                assert_eq!(
                    read(&status(&again, at(t0, 15))),
                    json!(["active", 1, [0, 1, 2, 3], []]),
                    "the attempt of rank {last} was seen last, and ranks 0 to {rank} have sent a batch"
                );
            }
        }
    }
}

/// The status, written at 20,000 ms, of the smaller job after the larger one: while it trains, or with both its ranks
/// closed.
fn smaller_job(t0: Instant, closed: bool) -> Value {
    let dog = killed_job_of_four(t0, Some(4));
    for rank in 0..2 {
        steps(&dog, rank, 200, 9_000 + i64::from(rank), Some(2), at(t0, 300));
        if closed {
            dog.stream_ended(&key(rank), true, at(t0, 302));
        }
    }
    let mut written = status(&dog, at(t0, 303));
    let summary = if closed { "finished" } else { "active" };
    assert_eq!(read(&written), json!([summary, 2, [0, 1], []]));
    written["written_at_ms"] = json!(20_000);
    written
}

/// A run of the smaller job that this server let go of, or found finished at a start: a late stream, or a late beat, of
/// a rank only the larger job had. The orders of the ranks its status names have not been read then.
#[test]
fn a_late_rank_of_the_larger_job_leaves_a_finished_run_taken_up_again_finished() {
    let t0 = Instant::now();
    let settled = smaller_job(t0, true);
    let mut found = Vec::new();
    for streams in [true, false] {
        let again = Watchdog::new(config());
        again.take_up(RUN, &settled, true, Some(3), at(t0, 400));
        if streams {
            steps(&again, 3, 100, 1_003, Some(4), at(t0, 400));
            again.stream_ended(&key(3), true, at(t0, 401));
        } else {
            claimed(&again, 3, 100, 1_003, at(t0, 400));
            again.heartbeat(&key(3), "train", 15.0, Some(9), None, at(t0, 400));
        }
        found.push(read(&status(&again, at(t0, 1000))));
    }
    assert_eq!(
        found,
        [json!(["finished", 2, [0, 1], []]), json!(["finished", 2, [0, 1], []])],
        "a late stream, a late beat"
    );
}

/// On a run taken up from a status, a rank past its size that has only beaten is left out only as one that status left
/// out: not when its attempt was first seen after the newest's or after the status was written, nor when the status
/// names it.
#[test]
fn a_rank_past_the_size_first_seen_since_the_status_or_named_in_it_is_still_judged() {
    let t0 = Instant::now();
    for closed in [false, true] {
        let written = smaller_job(t0, closed);
        let ranks = |seen_ms: i64| {
            let again = Watchdog::new(config());
            if closed {
                again.take_up(RUN, &written, true, Some(3), at(t0, 400));
            } else {
                assert_eq!(again.restore(RUN, &written, at(t0, 400)), Ok(true));
                for rank in 0..2 {
                    claimed(&again, rank, 200, 9_000 + i64::from(rank), at(t0, 400));
                }
            }
            claimed(&again, 3, 300, seen_ms, at(t0, 400));
            read(&status(&again, at(t0, 401)))[2].clone()
        };
        assert_eq!(ranks(1_003), json!([0, 1]), "closed: {closed}");
        assert_eq!(ranks(20_000), json!([0, 1, 3]), "closed: {closed}");
        if !closed {
            assert_eq!(
                ranks(9_500),
                json!([0, 1, 3]),
                "the first of a larger job, told after the status was made"
            );
        }
    }

    let mut named = status(&killed_job_of_four(t0, None), at(t0, 20));
    named["written_at_ms"] = json!(20_000);
    let again = Watchdog::new(config());
    assert_eq!(again.restore(RUN, &named, at(t0, 400)), Ok(true));
    for rank in 0..4 {
        claimed(&again, rank, 100, 1_000 + i64::from(rank), at(t0, 400));
    }
    steps(&again, 0, 200, 30_000, Some(2), at(t0, 400));
    assert_eq!(
        read(&status(&again, at(t0, 401)))[2],
        json!([0, 1, 2, 3]),
        "the status names ranks whose job said no size"
    );
}

/// What was found in the stored rows of a rank left out is still the run's, as the SDK's reader has it.
#[test]
fn the_incidents_of_a_rank_of_the_larger_job_are_still_listed() {
    let t0 = Instant::now();
    let dog = killed_job_of_four(t0, Some(4));
    for rank in 0..2 {
        steps(&dog, rank, 200, 9_000 + i64::from(rank), Some(2), at(t0, 300));
    }
    let status = status(&dog, at(t0, 301));
    let report = |attempt, kinds: &[&str]| RankReport {
        attempt,
        last_step: Some(9),
        kinds: kinds.iter().map(|kind| kind.to_string()).collect(),
        ..Default::default()
    };
    let mut reports = BTreeMap::from([(0, report(200, &[])), (1, report(200, &[])), (3, report(100, &[]))]);
    assert_eq!(run_state(&status, &reports), json!({"state": "healthy", "reasons": []}));
    reports.insert(3, report(100, &["update_spike"]));
    let found = run_state(&status, &reports);
    assert_eq!(
        (&found["state"], &found["reasons"][0]["kinds"]),
        (&json!("unhealthy"), &json!(["update_spike"]))
    );
}

#[test]
fn an_earlier_close_does_not_finish_a_retry_without_its_other_rank() {
    let t0 = Instant::now();
    for (old_size, sized_late, restarted) in [
        (2, false, false),
        (4, false, false),
        (2, true, false),
        (4, true, false),
        (2, true, true),
        (4, true, true),
    ] {
        let mut dog = Watchdog::new(config());
        for rank in 0..old_size {
            steps(
                &dog,
                rank,
                500 + i64::from(rank),
                1000 + i64::from(rank),
                Some(old_size),
                t0,
            );
            dog.stream_closed(&key(rank), closed(), at(t0, 1));
        }
        if sized_late {
            // The first batch of the retry's owner says no size; its second does.
            steps(&dog, 0, 200, 9000, None, at(t0, 299));
            if restarted {
                let again = Watchdog::new(config());
                assert_eq!(again.restore(RUN, &status(&dog, at(t0, 299)), at(t0, 299)), Ok(true));
                for rank in 0..old_size {
                    again.load_order(&key(rank), dog.order(&key(rank)), at(t0, 299));
                }
                again.stream_opened(&key(0), at(t0, 299));
                dog = again;
            }
            dog.batch(&key(0), 200, Some(10), Some(2), at(t0, 300));
        } else {
            steps(&dog, 0, 200, 9000, Some(2), at(t0, 300));
        }
        dog.stream_closed(&key(0), closed(), at(t0, 301));
        let first = status(&dog, at(t0, 302));
        assert_eq!(read(&first), json!(["active", 2, [0], []]));
        let clean = |attempt| RankReport {
            attempt,
            last_step: Some(9),
            ..Default::default()
        };
        let reports = BTreeMap::from([(0, clean(200)), (1, clean(501))]);
        let state = run_state_with_intake(&first, &reports, true);
        assert_eq!(state["state"], "unknown");
        assert_eq!(state["reasons"][0]["ranks"], json!([1]));
        assert_eq!(read(&status(&dog, at(t0, 361))), json!(["degraded", 2, [0], [1]]));
        steps(&dog, 1, 195, 12000, Some(2), at(t0, 400));
        dog.stream_closed(&key(1), closed(), at(t0, 401));
        assert_eq!(read(&status(&dog, at(t0, 402))), json!(["finished", 2, [0, 1], []]));
    }
}

#[test]
fn a_rank_with_a_longer_history_must_still_return_for_the_retry() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config());
    for (rank, attempt, time) in [(1, 60, 1u32), (1, 110, 3), (0, 100, 5)] {
        steps(
            &dog,
            rank,
            attempt,
            i64::from(time) * 1000,
            Some(2),
            at(t0, u64::from(time)),
        );
        dog.stream_closed(&key(rank), closed(), at(t0, u64::from(time) + 1));
    }
    assert_eq!(read(&status(&dog, at(t0, 7))), json!(["finished", 2, [0, 1], []]));

    steps(&dog, 0, 40, 10_000, Some(2), at(t0, 10));
    dog.stream_closed(&key(0), closed(), at(t0, 11));
    assert_eq!(read(&status(&dog, at(t0, 12))), json!(["active", 2, [0], []]));
    let mut partial = status(&dog, at(t0, 71));
    assert_eq!(read(&partial), json!(["degraded", 2, [0], [1]]));

    // A server whose clock is behind the status takes the run up: the rank that returns to it
    // is first seen before the time the status says, and has still returned.
    partial["written_at_ms"] = json!(1_000_000);
    let again = Watchdog::new(config());
    assert_eq!(again.restore(RUN, &partial, at(t0, 72)), Ok(true));
    for rank in 0..2 {
        again.load_order(&key(rank), dog.order(&key(rank)), at(t0, 72));
    }
    assert_eq!(read(&status(&again, at(t0, 73))), json!(["degraded", 2, [0], [1]]));
    for dog in [&dog, &again] {
        steps(dog, 1, 20, 75_000, Some(2), at(t0, 75));
        dog.stream_closed(&key(1), closed(), at(t0, 76));
        assert_eq!(read(&status(dog, at(t0, 150))), json!(["finished", 2, [0, 1], []]));
    }
}

#[test]
fn the_return_of_a_lost_rank_after_restart_keeps_the_first_rank_of_the_retry() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config());
    steps(&dog, 1, 60, 1_000, Some(2), at(t0, 1));
    dog.stream_closed(&key(1), closed(), at(t0, 2));
    steps(&dog, 1, 110, 3_000, Some(2), at(t0, 3));
    dog.stream_ended(&key(1), false, at(t0, 4));
    steps(&dog, 0, 100, 5_000, Some(2), at(t0, 5));
    dog.stream_closed(&key(0), closed(), at(t0, 6));
    steps(&dog, 0, 40, 10_000, Some(2), at(t0, 10));
    dog.stream_closed(&key(0), closed(), at(t0, 11));
    let reconnecting = status(&dog, at(t0, 12));
    assert_eq!(reconnecting["ranks"][1]["state"], "reconnecting");
    let clean = |attempt| RankReport {
        attempt,
        last_step: Some(9),
        ..Default::default()
    };
    let mut reports = BTreeMap::from([(0, clean(40)), (1, clean(110))]);
    let state = run_state_with_intake(&reconnecting, &reports, true);
    assert_eq!(state["state"], "unknown");
    assert_eq!(state["reasons"][0]["ranks"], json!([1]));
    reports.get_mut(&1).unwrap().kinds.push("update_spike".into());
    let incident = run_state(&reconnecting, &reports);
    assert_eq!(incident["state"], "unhealthy");
    assert_eq!(incident["reasons"][0]["kinds"], json!(["update_spike"]));

    let partial = status(&dog, at(t0, 100));
    assert_eq!(partial["ranks"][1]["state"], "lost");

    let again = Watchdog::new(config());
    assert_eq!(again.restore(RUN, &partial, at(t0, 101)), Ok(true));
    for rank in 0..2 {
        again.load_order(&key(rank), dog.order(&key(rank)), at(t0, 101));
    }
    steps(&again, 1, 20, 102_000, Some(2), at(t0, 102));
    again.stream_closed(&key(1), closed(), at(t0, 103));
    let returned = status(&again, at(t0, 200));
    assert_eq!(read(&returned), json!(["finished", 2, [0, 1], []]));
    reports.insert(1, clean(20));
    assert_eq!(run_state(&returned, &reports)["state"], "healthy");
}

#[test]
fn a_heartbeat_before_restart_gives_a_retry_its_own_grace_period() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config());
    for rank in 0..2 {
        steps(&dog, rank, 100, 1_000, Some(2), t0);
        dog.stream_closed(&key(rank), closed(), at(t0, 1));
    }
    claimed(&dog, 0, 40, 300_000, at(t0, 300));
    dog.heartbeat(&key(0), "train", 1.0, None, None, at(t0, 300));
    let again = Watchdog::new(config());
    let restart = at(t0, 310);
    assert_eq!(again.restore(RUN, &status(&dog, at(t0, 301)), restart), Ok(true));
    for rank in 0..2 {
        again.load_order(&key(rank), dog.order(&key(rank)), restart);
    }
    again.stream_opened(&key(0), at(restart, 1));
    again.batch(&key(0), 40, Some(9), Some(2), at(restart, 1));
    again.stream_closed(&key(0), closed(), at(restart, 2));
    assert_eq!(read(&status(&again, at(restart, 3))), json!(["active", 2, [0], []]));
    assert_eq!(read(&status(&again, at(restart, 62))), json!(["degraded", 2, [0], [1]]));
}

#[test]
fn a_retry_follows_the_arrival_of_the_owners_when_their_clocks_disagree() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config());
    for (rank, attempt) in [(0, 100), (1, 180)] {
        steps(&dog, rank, attempt, 1_000 + i64::from(rank), Some(2), t0);
        dog.stream_closed(&key(rank), closed(), at(t0, 1));
    }
    steps(&dog, 0, 200, 9_000, Some(2), at(t0, 300));
    dog.stream_closed(&key(0), closed(), at(t0, 301));
    assert_eq!(read(&status(&dog, at(t0, 400))), json!(["degraded", 2, [0], [1]]));
    steps(&dog, 1, 110, 12_000, Some(2), at(t0, 401));
    dog.stream_closed(&key(1), closed(), at(t0, 402));
    assert_eq!(read(&status(&dog, at(t0, 500))), json!(["finished", 2, [0, 1], []]));
}

#[test]
fn a_heartbeat_before_a_resize_is_not_newer_because_its_sender_clock_is_ahead() {
    let t0 = Instant::now();
    for skewed in [302, 301] {
        let dog = killed_job_of_four(t0, Some(4));
        for (rank, attempt) in [(0, 200), (1, 201), (2, skewed), (3, 303)] {
            claimed(&dog, rank, attempt, 9_000 + i64::from(rank), at(t0, 11));
        }
        for rank in 0..2 {
            steps(
                &dog,
                rank,
                300 + i64::from(rank),
                20_000 + i64::from(rank),
                Some(2),
                at(t0, 20),
            );
            dog.stream_closed(&key(rank), closed(), at(t0, 21));
        }
        let finished = status(&dog, at(t0, 2000));
        assert_eq!(read(&finished), json!(["finished", 2, [0, 1], []]));
        assert_eq!(finished["incidents"], json!([]));

        claimed(&dog, 3, 400, 30_000, at(t0, 2001));
        assert_eq!(read(&status(&dog, at(t0, 2002)))[2], json!([0, 1, 3]));
    }
}

#[test]
fn a_heartbeat_only_retry_does_not_leave_extra_ranks_owing_steps_after_a_resize() {
    let t0 = Instant::now();
    for restart in [false, true] {
        for size in [1, 2] {
            let mut dog = killed_job_of_four(t0, Some(4));
            for rank in 0..4 {
                claimed(&dog, rank, 200 + i64::from(rank), 9_000 + i64::from(rank), at(t0, 11));
            }
            if restart {
                let again = Watchdog::new(config());
                assert_eq!(again.restore(RUN, &status(&dog, at(t0, 12)), at(t0, 13)), Ok(true));
                for rank in 0..4 {
                    again.load_order(&key(rank), dog.order(&key(rank)), at(t0, 13));
                }
                dog = again;
            }
            for rank in 0..size {
                steps(
                    &dog,
                    rank,
                    300 + i64::from(rank),
                    20_000 + i64::from(rank),
                    Some(size),
                    at(t0, 20),
                );
                dog.stream_closed(&key(rank), closed(), at(t0, 21));
            }
            let final_status = status(&dog, at(t0, 2000));
            assert_eq!(
                read(&final_status),
                json!(["finished", size, (0..size).collect::<Vec<_>>(), []])
            );
            assert_eq!(final_status["incidents"], json!([]));
        }
    }
}

/// Two ranks of a killed job of four are started again and say their job's size before any step of theirs is stored, as a
/// scalar row logged before training does. The server is started again twice before that step, and hears a beat of each
/// old rank after each start, as it does from the beat files a records folder still holds. The two alone are judged
/// throughout, with no step and no incident, and their close finishes the run.
#[test]
fn a_size_said_before_the_first_step_outlives_two_restarts() {
    let t0 = Instant::now();
    let mut dog = killed_job_of_four(t0, Some(4));
    for rank in 0..2 {
        let attempt = 200 + i64::from(rank);
        claimed(&dog, rank, attempt, 9_000 + i64::from(rank), at(t0, 11));
        dog.batch(&key(rank), attempt, None, Some(2), at(t0, 11));
    }
    let said = status(&dog, at(t0, 12));
    assert_eq!(
        (&said["world_size"], &read(&said)[2]),
        (&json!(2), &json!([0, 1])),
        "{said}"
    );
    for start in [13, 16] {
        let again = Watchdog::new(config());
        assert_eq!(
            again.restore(RUN, &status(&dog, at(t0, start - 1)), at(t0, start)),
            Ok(true)
        );
        for rank in 0..4 {
            again.load_order(&key(rank), dog.order(&key(rank)), at(t0, start));
        }
        for rank in 2..4 {
            assert!(again.attempt_seen(&key(rank), 100, at(t0, start)));
            again.heartbeat(&key(rank), "train", 15.0, Some(20), None, at(t0, start));
        }
        let said = status(&again, at(t0, start + 1));
        assert_eq!(
            (&said["world_size"], &read(&said)[2]),
            (&json!(2), &json!([0, 1])),
            "{said}"
        );
        let steps: Vec<&Value> = said["ranks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|rank| &rank["last_step"])
            .collect();
        assert_eq!(json!(steps), json!([null, null]));
        assert_eq!((&said["missing_ranks"], &said["incidents"]), (&json!([]), &json!([])));
        dog = again;
    }
    for rank in 0..2 {
        dog.stream_opened(&key(rank), at(t0, 20));
        dog.batch(&key(rank), 200 + i64::from(rank), Some(39), Some(2), at(t0, 20));
        dog.stream_closed(&key(rank), closed(), at(t0, 21));
    }
    let done = status(&dog, at(t0, 2000));
    assert_eq!(read(&done), json!(["finished", 2, [0, 1], []]));
    assert_eq!(done["incidents"], json!([]));
}

/// A killed job of four is started again as four processes that share no process group: each claims an attempt of its own
/// and beats, and rank 0, seen last, stores a step and says a world of one while the other three beat and have stored
/// none. They may be training, so all four are judged, also after rank 0 has closed; once their beats are stale, rank 0
/// alone finishes the run, with no incident.
#[test]
fn ranks_that_beat_beside_a_world_of_one_are_judged_until_their_beats_are_stale() {
    let t0 = Instant::now();
    let dog = killed_job_of_four(t0, Some(4));
    for rank in 0..4 {
        let seen = if rank == 0 { 9_010 } else { 9_000 + i64::from(rank) };
        claimed(&dog, rank, 200 + i64::from(rank), seen, at(t0, 11));
        dog.heartbeat(&key(rank), "train", 1.0, None, None, at(t0, 11));
    }
    dog.stream_opened(&key(0), at(t0, 12));
    dog.batch(&key(0), 200, Some(9), Some(1), at(t0, 12));
    for rank in 1..4 {
        dog.heartbeat(&key(rank), "train", 1.0, None, None, at(t0, 13));
    }
    assert_eq!(read(&status(&dog, at(t0, 14))), json!(["active", 1, [0, 1, 2, 3], []]));
    dog.stream_closed(&key(0), closed(), at(t0, 15));
    for rank in 1..4 {
        dog.heartbeat(&key(rank), "train", 1.0, None, None, at(t0, 16));
    }
    assert_eq!(read(&status(&dog, at(t0, 17))), json!(["active", 1, [0, 1, 2, 3], []]));
    let done = status(&dog, at(t0, 2000));
    assert_eq!(read(&done), json!(["finished", 1, [0], []]));
    assert_eq!(done["incidents"], json!([]));
}

/// A killed job of four is started again as four processes that share no process group: each claims an attempt of its own
/// and beats, ranks 1 to 3 send a scalar row before their first step, saying a world of one, and die; rank 0, seen last,
/// trains under a world of one and closes. A process's own rows with no step make it a member that says its size, so
/// ranks 1 to 3 are judged, and once they are critical the run is stalled for them.
#[test]
fn processes_of_one_that_log_a_scalar_and_die_before_a_step_are_a_stall() {
    let t0 = Instant::now();
    let dog = killed_job_of_four(t0, Some(4));
    for rank in 0..4 {
        let seen = if rank == 0 { 9_010 } else { 9_000 + i64::from(rank) };
        claimed(&dog, rank, 200 + i64::from(rank), seen, at(t0, 11));
        dog.heartbeat(&key(rank), "train", 1.0, None, None, at(t0, 11));
    }
    for rank in 1..4 {
        dog.stream_opened(&key(rank), at(t0, 12));
        dog.batch(&key(rank), 200 + i64::from(rank), None, Some(1), at(t0, 12));
        dog.stream_ended(&key(rank), false, at(t0, 13));
    }
    dog.stream_opened(&key(0), at(t0, 14));
    dog.batch(&key(0), 200, Some(9), Some(1), at(t0, 14));
    dog.stream_closed(&key(0), closed(), at(t0, 15));
    let done = status(&dog, at(t0, 2000));
    assert_eq!(read(&done), json!(["stalled", 1, [0, 1, 2, 3], []]));
    let named: Vec<Value> = done["incidents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|incident| {
            json!([
                incident["kind"],
                incident["ranks"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|rank| &rank["rank"])
                    .collect::<Vec<_>>()
            ])
        })
        .collect();
    assert_eq!(json!(named), json!([["job_stalled", [1, 2, 3]]]), "{done}");
}

const HOUR: i64 = 3_600_000;
const DAY: i64 = 86_400_000;

/// The files of a job of four, killed, whose sessions began at `first`, and of the job started again under its run ID at
/// `second` (attempt numbers, the senders' clocks), whose first `again` ranks closed, all read at 1 s, rank by rank in
/// `ranks`, the first at `read` by the server's clock and each next 10 ms later. The folder holds one run manifest, the
/// newer job's, so every rank's batches say its `world`.
fn read_after_both_at(
    t0: Instant,
    ranks: [i32; 4],
    world: i32,
    again: i32,
    first: [i64; 4],
    second: [i64; 4],
    read: i64,
) -> Watchdog {
    let dog = Watchdog::new(config());
    for (place, rank) in (0i64..).zip(ranks) {
        let seen = read + 10 * place;
        let of = usize::try_from(rank).unwrap();
        steps(&dog, rank, first[of], seen, Some(world), at(t0, 1));
        dog.stream_ended(&key(rank), false, at(t0, 1));
        if rank < again {
            steps(&dog, rank, second[of], seen + 1, Some(world), at(t0, 1));
            dog.stream_ended(&key(rank), true, at(t0, 2));
        }
    }
    dog
}

fn moved(times: [i64; 4], by: [i64; 4]) -> [i64; 4] {
    [0, 1, 2, 3].map(|rank| times[rank] + by[rank])
}

/// Every rank's clock `ahead` of the server's: the files of both jobs are read 30 s after the newer job began by the
/// server's clock, which is before its attempt numbers when the senders' clock is ahead by more.
#[test]
fn a_smaller_job_read_after_both_is_judged_by_its_own_size_on_a_senders_clock_an_hour_ahead() {
    let t0 = Instant::now();
    for ahead in [HOUR, DAY, -HOUR, -DAY, 0] {
        for ranks in [[0, 1, 2, 3], [3, 2, 1, 0]] {
            let by = [ahead; 4];
            let dog = read_after_both_at(t0, ranks, 2, 2, moved(FIRST, by), moved(SECOND, by), SECOND[0] + 30_000);
            assert_eq!(
                read(&status(&dog, at(t0, 1000))),
                json!(["finished", 2, [0, 1], []]),
                "senders' clock {ahead} ms ahead, ranks read in the order {ranks:?}"
            );
        }
    }
}

/// The killed job's ranks are read half a second after the newer job began, by the server's clock, on a senders' clock a
/// second ahead of it, or a second behind.
#[test]
fn the_ranks_of_the_larger_job_read_a_second_after_the_smaller_began_on_a_clock_a_second_ahead_are_left_out() {
    let t0 = Instant::now();
    for ahead in [1_000, -1_000, 0] {
        let by = [ahead; 4];
        let dog = read_after_both_at(
            t0,
            [0, 1, 2, 3],
            2,
            2,
            moved(FIRST, by),
            moved(SECOND, by),
            SECOND[0] + 500,
        );
        assert_eq!(
            read(&status(&dog, at(t0, 1000))),
            json!(["finished", 2, [0, 1], []]),
            "senders' clock {ahead} ms ahead"
        );
    }
}

/// The senders of one job do not agree: the newer job's rank 1 runs a day ahead of rank 0, or the killed job's ranks past
/// rank 0 an hour ahead of it. Whichever of the two ranks started again the server saw last, the killed job's ranks are
/// left out.
#[test]
fn the_larger_jobs_ranks_are_left_out_whichever_restarted_rank_was_seen_last() {
    let t0 = Instant::now();
    let cases = [
        ("the newer job's rank 1 a day ahead", [0; 4], [0, DAY, 0, 0]),
        ("the newer job's rank 1 a day behind", [0; 4], [0, -DAY, 0, 0]),
        (
            "the killed job's ranks 1 to 3 an hour ahead",
            [0, HOUR, HOUR, HOUR],
            [0; 4],
        ),
        (
            "the killed job's ranks 1 to 3 an hour behind",
            [0, -HOUR, -HOUR, -HOUR],
            [0; 4],
        ),
    ];
    for (what, old, new) in cases {
        for ranks in [[2, 3, 0, 1], [2, 3, 1, 0], [0, 1, 2, 3]] {
            let dog = read_after_both_at(
                t0,
                ranks,
                2,
                2,
                moved(FIRST, old),
                moved(SECOND, new),
                SECOND[0] + 30_000,
            );
            assert_eq!(
                read(&status(&dog, at(t0, 1000))),
                json!(["finished", 2, [0, 1], []]),
                "{what}, ranks read in the order {ranks:?}"
            );
        }
    }
}

/// What the attempt numbers cannot tell leaves a rank judged, and a rank of the job that runs is never left out, whatever
/// the senders' clocks say: a job that grows from two ranks to four, read after both (and with its ranks 2 and 3 on a
/// clock an hour off ranks 0 and 1); a job started again on one rank at the same size; ranks past the newer job's size
/// whose numbers are no nearer the attempts the newer job replaced than its own; the larger job watched live, with and
/// without a restart of the server in between.
#[test]
fn a_rank_of_the_job_that_runs_is_never_left_out_whatever_the_senders_clocks() {
    let t0 = Instant::now();
    for ahead in [0, 1_000, -1_000, 60_000, -60_000, HOUR, -HOUR, DAY, -DAY] {
        for off in [0, HOUR, -HOUR] {
            let first = moved(FIRST, [ahead; 4]);
            let second = moved(SECOND, [ahead, ahead, ahead + off, ahead + off]);
            let dog = Watchdog::new(config());
            for (place, rank) in (0i64..).zip([0, 1, 2, 3]) {
                let of = usize::try_from(rank).unwrap();
                let seen = SECOND[0] + 30_000 + 10 * place;
                if rank < 2 {
                    steps(&dog, rank, first[of], seen, Some(4), at(t0, 1));
                    dog.stream_ended(&key(rank), false, at(t0, 1));
                }
                steps(&dog, rank, second[of], seen + 1, Some(4), at(t0, 1));
                dog.stream_ended(&key(rank), true, at(t0, 2));
            }
            assert_eq!(
                read(&status(&dog, at(t0, 1000))),
                json!(["finished", 4, [0, 1, 2, 3], []]),
                "a job of two grown to four, clock {ahead} ms ahead, ranks 2 and 3 {off} ms off"
            );
        }

        let dog = Watchdog::new(config());
        for rank in 0..4 {
            let of = usize::try_from(rank).unwrap();
            steps(&dog, rank, FIRST[of] + ahead, FIRST[0] + 1_000, Some(4), at(t0, 1));
        }
        dog.stream_ended(&key(0), false, at(t0, 299));
        steps(&dog, 0, SECOND[0] + ahead, SECOND[0] + 1_000, Some(4), at(t0, 300));
        for rank in 1..4 {
            dog.batch(
                &key(rank),
                FIRST[usize::try_from(rank).unwrap()] + ahead,
                Some(10),
                Some(4),
                at(t0, 300),
            );
        }
        assert_eq!(
            read(&status(&dog, at(t0, 301))),
            json!(["active", 4, [0, 1, 2, 3], []]),
            "rank 0 alone started again, clock {ahead} ms ahead"
        );

        let middle = (FIRST[0] + 2 + SECOND[0]) / 2 + ahead;
        for (two, three) in [(middle, middle), (middle + 1, middle + 2)] {
            let dog = read_after_both_at(
                t0,
                [0, 1, 2, 3],
                2,
                2,
                [FIRST[0] + ahead, FIRST[0] + 2 + ahead, two, three],
                moved(SECOND, [ahead; 4]),
                SECOND[0] + 30_000,
            );
            assert_eq!(
                read(&status(&dog, at(t0, 1000)))[2],
                json!([0, 1, 2, 3]),
                "ranks 2 and 3 began as near the newer job's sessions as the killed job's, or nearer: {two}, {three}"
            );
        }

        for restarted in [false, true] {
            let live = Watchdog::new(config());
            for rank in 0..4 {
                let of = usize::try_from(rank).unwrap();
                steps(&live, rank, FIRST[of] + ahead, FIRST[0] + 2_000, Some(4), at(t0, 1));
                live.stream_ended(&key(rank), false, at(t0, 10));
            }
            let dog = if restarted {
                let again = Watchdog::new(config());
                assert_eq!(again.restore(RUN, &status(&live, at(t0, 11)), at(t0, 12)), Ok(true));
                for rank in 0..4 {
                    again.load_order(&key(rank), live.order(&key(rank)), at(t0, 12));
                }
                again
            } else {
                live
            };
            for rank in 0..2 {
                let of = usize::try_from(rank).unwrap();
                steps(&dog, rank, SECOND[of] + ahead, SECOND[0] + 2_000, Some(2), at(t0, 14));
            }
            assert_eq!(
                read(&status(&dog, at(t0, 15))),
                json!(["active", 2, [0, 1], []]),
                "the larger job watched live, clock {ahead} ms ahead, the server restarted in between: {restarted}"
            );
        }
    }
}
