//! What a test holds of the allocator, for tests that hold the ingest quota to the memory it stands for. Counted per
//! thread, so that tests running beside one another do not count each other's: a test on a current-thread runtime
//! (`#[tokio::test]`) over a store in memory has its server on its own thread too.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static HELD: Cell<isize> = const { Cell::new(0) };
    static MOST: Cell<isize> = const { Cell::new(0) };
}

/// The bytes this thread allocated and has not freed. Only a difference of two looks means anything.
pub fn held() -> isize {
    HELD.with(Cell::get)
}

/// What `run` gives, and the most bytes this thread held while it ran over what it held before.
pub fn most_held<T>(run: impl FnOnce() -> T) -> (T, isize) {
    let before = held();
    MOST.with(|most| most.set(before));
    let given = run();
    (given, MOST.with(Cell::get) - before)
}

fn count(bytes: isize) {
    let _ = HELD.try_with(|held| {
        held.set(held.get() + bytes);
        let _ = MOST.try_with(|most| most.set(most.get().max(held.get())));
    });
}

struct PerThread;

// SAFETY: every call is the system allocator's own; the count beside it allocates nothing.
unsafe impl GlobalAlloc for PerThread {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count(size as isize - layout.size() as isize);
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static COUNTED: PerThread = PerThread;
