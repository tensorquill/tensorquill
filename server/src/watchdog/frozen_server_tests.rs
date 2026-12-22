//! A server that was stopped and let go on ([`Watchdog::running`]): the time it did not run is in no clock of any rank.
//! The clock is made up. Until Dec 22, 2026 the first status after such a stop called every healthy rank stopped.

use super::test_support::{at, config, key, RUN};
use super::*;

/// `value` without the host's time, which a status and each of its incidents give.
fn timeless(value: &mut Value) {
    match value {
        Value::Object(object) => {
            object.remove("written_at_ms");
            object.values_mut().for_each(timeless);
        }
        Value::Array(items) => items.iter_mut().for_each(timeless),
        _ => {}
    }
}

/// Every status at `now`, without the host's time.
fn statuses(dog: &Watchdog, now: Instant) -> BTreeMap<String, Value> {
    let mut statuses = dog.statuses(now, true);
    statuses.values_mut().for_each(timeless);
    statuses
}

/// What the ranks of the run do at each second: 0 steps until it is dropped at 130 s, well; 1 hangs after its first
/// step; 2 hangs and is dropped at 90 s; 3 is in an evaluation that works until 150 s; 4's capture stopped, and its
/// heartbeats end at 140 s; 5 is read from a folder and beats until 120 s; 6 has stored nothing when its job is started
/// again at 80 s, and then its first step at 170 s, which sets its cadence; 7 finished; 8 was lost already; 9 is as 2.
/// The two ranks of the run `other` are in the window a restart gave them. A stream of an earlier attempt is open from
/// 95 s to 160 s on 2, on 7 and on the first of `other`; no stream opens again on 9 and on the second of `other`.
fn events(dog: &Watchdog, second: u64, now: Instant) {
    if second == 0 {
        for rank in [0, 1, 2, 3, 4, 6, 7, 8, 9] {
            assert!(dog.attempt_seen(&key(rank), 1, now));
            dog.stream_opened(&key(rank), now);
            if rank != 6 {
                dog.batch(&key(rank), 1, Some(9), Some(10), now);
            }
        }
        dog.capture_stopped(&key(4), "sink_error", now);
        let end = RankEnd::closed("closed", None);
        dog.stream_closed(&key(7), StreamClose::Clean(Some(end)), now);
        dog.stream_ended(&key(8), false, now);
    }
    let work = second as i64 + 1;
    let earlier = [key(2), key(7), ("other".to_string(), 0)];
    if second < 130 {
        dog.heartbeat(&key(0), "train", 5.0, Some(work), None, now);
        dog.batch(&key(0), 1, Some(9 + work), Some(10), now);
    }
    dog.heartbeat(&key(1), "train", 5.0, Some(1), None, now);
    dog.heartbeat(&key(3), "eval", 5.0, Some(work.min(150)), None, now);
    if second < 140 {
        dog.heartbeat(&key(4), "train", 5.0, Some(1), None, now);
    }
    if second < 120 {
        let beat = FolderBeat {
            attempt: Some(1),
            beat: work,
            phase: "train".to_string(),
            interval_seconds: 5.0,
            work: Some(work),
            capture_stopped: None,
            capture_stopped_step: None,
        };
        dog.folder_beat(&key(5), &beat, now);
        dog.batch(&key(5), 1, Some(work), Some(10), now);
    }
    match second {
        80 => assert!(dog.attempt_seen(&key(6), 2, now)),
        90 => [2, 9].iter().for_each(|rank| dog.stream_ended(&key(*rank), false, now)),
        95 => earlier.iter().for_each(|key| dog.stream_opened(key, now)),
        130 => dog.stream_ended(&key(0), false, now),
        160 => earlier.iter().for_each(|key| dog.stream_superseded(key, now)),
        170 => dog.batch(&key(6), 2, Some(1), Some(10), now),
        _ => {}
    }
}

/// A server stopped at 100 s, for a little longer than [`NOT_RUNNING`] or for a day, says at every second it runs what
/// one that was never stopped says, a run in its fresh window after a restart among them: whether what comes first when
/// it goes on is a look at the ranks or news of one.
#[test]
fn a_server_that_was_stopped_says_what_one_that_ran_all_along_says() {
    let t0 = Instant::now();
    let earlier = Watchdog::new(config());
    earlier.stream_opened(&("other".to_string(), 0), t0);
    earlier.stream_opened(&("other".to_string(), 1), t0);
    let file = earlier.statuses(at(t0, 5), false)["other"].clone();
    for (stopped, news_first) in [(6, false), (6, true), (86_400, false), (86_400, true)] {
        let (ran, frozen) = (Watchdog::new(config()), Watchdog::new(config()));
        for second in 0..700 {
            let late = if second > 100 { stopped } else { 0 };
            for (dog, now) in [(&ran, at(t0, second)), (&frozen, at(t0, second + late))] {
                if second == 70 {
                    assert_eq!(dog.restore("other", &file, now), Ok(true));
                }
                events(dog, second, now);
                dog.running(now);
            }
            if second == 100 {
                for (dog, now) in [(&ran, at(t0, 100)), (&frozen, at(t0, 100 + stopped))] {
                    if news_first {
                        dog.stream_ended(&key(3), false, now);
                        dog.stream_opened(&key(3), now);
                    }
                }
                let said = statuses(&ran, at(t0, 100));
                assert_eq!(said[RUN]["ranks"][0]["state"], "active");
                assert_eq!(said[RUN]["ranks"][1]["severity"], "warning");
                assert_eq!(statuses(&frozen, at(t0, 100 + stopped)), said, "stopped {stopped} s");
            }
            assert_eq!(
                statuses(&frozen, at(t0, second + late + if second == 100 { stopped } else { 0 })),
                statuses(&ran, at(t0, second)),
                "stopped {stopped} s, at {second} s"
            );
        }
    }
}

/// A server whose timer is late by no more than [`NOT_RUNNING`] was running: nothing is left out.
#[test]
fn a_late_timer_is_not_a_stop() {
    let t0 = Instant::now();
    let (silent, late) = (Watchdog::new(config()), Watchdog::new(config()));
    for second in 0..400 {
        for dog in [&silent, &late] {
            events(dog, second, at(t0, second));
        }
        if second % NOT_RUNNING.as_secs() == 0 {
            late.running(at(t0, second));
        }
        assert_eq!(
            statuses(&late, at(t0, second)),
            statuses(&silent, at(t0, second)),
            "{second} s"
        );
    }
}

/// What came between the last word of the server and its stop is no later than its going on, so the rank has its
/// silence threshold (60 s) from there and not more.
#[test]
fn no_clock_starts_after_the_server_goes_on() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config());
    dog.stream_opened(&key(0), at(t0, 98));
    dog.batch(&key(0), 1, Some(8), Some(1), at(t0, 99));
    dog.running(at(t0, 100));
    dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 104));
    let state = |second: u64| dog.statuses(at(t0, second), true)[RUN]["ranks"][0]["state"].clone();
    assert_eq!(state(1_100), "active");
    for second in (1_100..=1_161).step_by(5) {
        dog.running(at(t0, second));
    }
    assert_eq!(state(1_160), "active");
    assert_eq!(state(1_161), "silent");
}
