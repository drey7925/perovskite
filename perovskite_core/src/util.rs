use std::{
    fmt::Debug,
    ops::{Deref, DerefMut},
    sync::{
        atomic::{AtomicU32, AtomicUsize},
        Arc,
    },
    time::Instant,
};

use bytemuck::Zeroable;
use rand::Rng;

use crate::{
    block_id::AtomicBlockIdExt,
    constants::{CHUNK_SIZE, CHUNK_VOLUME, PADDED_CHUNK_SIZE, PADDED_CHUNK_VOLUME},
    vertical_occlusion::BlockIdStorage,
};
// TODO: Conditionally replace with a ZST based on a feature flag

static TRACE_RATE_DENOMINATOR: AtomicUsize = AtomicUsize::new(1048576);

pub fn set_trace_rate_denominator(val: usize) {
    TRACE_RATE_DENOMINATOR.store(val, std::sync::atomic::Ordering::Relaxed);
}

struct TraceBufferInner {
    created: Instant,
    buf: std::sync::mpsc::SyncSender<(Instant, &'static str)>,
    buf_recv: std::sync::Mutex<std::sync::mpsc::Receiver<(Instant, &'static str)>>,
}

pub struct TraceBuffer {
    inner: Option<Arc<TraceBufferInner>>,
}
impl Clone for TraceBuffer {
    fn clone(&self) -> Self {
        self.log("Cloning trace buffer");
        Self {
            inner: self.inner.clone(),
        }
    }
}
impl Debug for TraceBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.inner.is_some() {
            f.write_str("TraceBuffer")
        } else {
            f.write_str("Empty TraceBuffer")
        }
    }
}

impl TraceBuffer {
    pub fn new(force_print: bool) -> TraceBuffer {
        if force_print
            || rand::thread_rng().gen_bool(
                1.0 / TRACE_RATE_DENOMINATOR.load(std::sync::atomic::Ordering::Relaxed) as f64,
            )
        {
            Self::new_filled()
        } else {
            Self::empty()
        }
    }
    pub fn log(&self, msg: &'static str) {
        if let Some(inner) = self.inner.as_ref() {
            let _ = inner.buf.try_send((Instant::now(), msg));
        }
    }
    fn new_filled() -> TraceBuffer {
        let (tx, rx) = std::sync::mpsc::sync_channel(4096);
        let inner = TraceBufferInner {
            created: Instant::now(),
            buf: tx,
            buf_recv: std::sync::Mutex::new(rx),
        };
        TraceBuffer {
            inner: Some(Arc::new(inner)),
        }
    }
    pub fn empty() -> TraceBuffer {
        TraceBuffer { inner: None }
    }
}
impl Drop for TraceBufferInner {
    fn drop(&mut self) {
        eprintln!("+-----TRACE-----");
        let mut prev_nanos = 0;
        for (i, (when, msg)) in self.buf_recv.lock().unwrap().try_iter().enumerate() {
            let nanos = (when - self.created).as_nanos();
            let diff = nanos - prev_nanos;
            prev_nanos = nanos;
            eprintln!("| {: >4} {: >12} (+{: >12}): {}", i, nanos, diff, msg);
        }
    }
}

pub trait TraceLog {
    fn log(&self, msg: &'static str);
}

pub trait LogInspect: Sized {
    fn trace_point(self, tracer: &TraceBuffer, message: &'static str) -> Self {
        tracer.log(message);
        self
    }
}
impl<T> LogInspect for T {}

/// An atomic variation of std::time::Instant, able to count
/// about 584 years from when it is constructed with new.
/// It cannot represent times before when it was constructed.
///
/// TODO: On machines that do not support 64-bit atomics,
/// provide a fallback that uses a mutex instead.
///
/// Note: This is tailored for some specific uses in Perovskite
/// (both client and server, hence in the core crate), and isn't
/// intended to be used by general outside usages.
pub struct AtomicInstant {
    initial: std::time::Instant,
    offset: std::sync::atomic::AtomicU64,
}
impl AtomicInstant {
    pub fn new() -> AtomicInstant {
        AtomicInstant {
            initial: std::time::Instant::now(),
            offset: std::sync::atomic::AtomicU64::new(0),
        }
    }
    pub fn get_acquire(&self) -> std::time::Instant {
        let offset = self.offset.load(std::sync::atomic::Ordering::Acquire);
        self.initial + std::time::Duration::from_nanos(offset)
    }
    pub fn update_now_release(&self) {
        self.update_to_release(std::time::Instant::now());
    }
    pub fn get_relaxed(&self) -> std::time::Instant {
        let offset = self.offset.load(std::sync::atomic::Ordering::Relaxed);
        self.initial + std::time::Duration::from_nanos(offset)
    }
    pub fn update_now_relaxed(&self) {
        self.update_to_relaxed(std::time::Instant::now());
    }
    pub fn update_to_release(&self, when: std::time::Instant) {
        if when < self.initial {
            panic!(
                "Attempted to set an instant ({:?}) before AtomicInstant was constructed ({:?})",
                when, self.initial
            );
        }
        let offset = when
            .duration_since(self.initial)
            .as_nanos()
            .try_into()
            .unwrap();
        self.offset
            .store(offset, std::sync::atomic::Ordering::Release);
    }
    pub fn update_to_relaxed(&self, when: std::time::Instant) {
        if when < self.initial {
            panic!(
                "Attempted to set an instant ({:?}) before AtomicInstant was constructed ({:?})",
                when, self.initial
            );
        }
        let offset = when
            .duration_since(self.initial)
            .as_nanos()
            .try_into()
            .unwrap();
        self.offset
            .store(offset, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Converts a flat unpadded CHUNK_VOLUME (network format) buffer to an in-memory buffer with padding
/// (i.e. the encoding used by the client and singleplayer-configured server code).
pub fn pad_chunk_buffer(
    dst: &[AtomicU32; PADDED_CHUNK_VOLUME],
    src: &[impl BlockIdStorage; CHUNK_VOLUME],
) {
    for i in 0..CHUNK_SIZE {
        for j in 0..CHUNK_SIZE {
            for k in 0..CHUNK_SIZE {
                dst[(i + 1) * PADDED_CHUNK_SIZE * PADDED_CHUNK_SIZE
                    + (j + 1) * PADDED_CHUNK_SIZE
                    + (k + 1)]
                    .store_block_relaxed(
                        src[i * CHUNK_SIZE * CHUNK_SIZE + j * CHUNK_SIZE + k].read(),
                    );
            }
        }
    }
}

pub fn unpad_chunk_buffer(
    dst: &mut [impl BlockIdStorage; CHUNK_VOLUME],
    src: &[AtomicU32; PADDED_CHUNK_VOLUME],
) {
    for i in 0..CHUNK_SIZE {
        for j in 0..CHUNK_SIZE {
            for k in 0..CHUNK_SIZE {
                dst[i * CHUNK_SIZE * CHUNK_SIZE + j * CHUNK_SIZE + k].write(
                    src[(i + 1) * PADDED_CHUNK_SIZE * PADDED_CHUNK_SIZE
                        + (j + 1) * PADDED_CHUNK_SIZE
                        + (k + 1)]
                        .load_block_relaxed(),
                );
            }
        }
    }
}

#[derive(Zeroable)]
#[zeroable(bound = "T: Zeroable")]
// Some Intel machines allegedly have shenanigans with a prefetcher bringing in an adjacent
// 64B cacheline, making an effective transfer of 128B.
// Also, Apple Silicon reports 128B.
// We don't use crossbeam::utils::CachePadded because it is not bytemuck::Zeroable.
#[repr(align(128))]
pub struct CachelineAligned<T>(pub T);
impl<T> Deref for CachelineAligned<T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl<T> DerefMut for CachelineAligned<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

// Shared between client and server in the local singleplayer case.
pub type SharedPaddedChunkBuffer = Arc<CachelineAligned<[AtomicU32; PADDED_CHUNK_VOLUME]>>;
