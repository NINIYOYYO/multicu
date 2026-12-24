//! Fresh-frame handoff for real-time media capture adapters.
//!
//! The mailbox retains only the newest captured frame. A slow encoder or sender
//! therefore cannot build an unbounded backlog of stale desktop images.
//! Encoding and transport are separate consumers of the mailbox.

#[cfg(all(windows, feature = "wgc"))]
pub mod wgc;

#[cfg(all(feature = "realtime", feature = "media-codecs"))]
pub mod realtime_video;

pub mod audio;
pub mod observation;

#[cfg(windows)]
pub mod dxgi_capture;

#[cfg(windows)]
pub mod wasapi;

#[cfg(feature = "media-codecs")]
pub mod realtime_audio;

#[cfg(all(windows, feature = "media-codecs"))]
pub mod session_audio;

use std::{
    ptr,
    sync::{
        Arc, Condvar, Mutex, PoisonError,
        atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use crate::backend::Frame;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FramePublishError {
    EmptyFrame,
    TooManyPixels { actual: u64, maximum: u64 },
    InvalidBufferLength { expected: usize, actual: usize },
    SequenceExhausted,
    Closed,
}

/// Shared lease for a CPU-mapped capture buffer owned by a platform producer.
///
/// The producer keeps the mapping alive and only unmaps or reuses it after
/// confirming it holds the sole `Arc` (via `Arc::get_mut`), so any snapshot
/// carrying a `MappedFrame` keeps the underlying mapped memory valid for reads.
#[derive(Debug)]
pub struct MappedLease {
    data: AtomicPtr<u8>,
    len: AtomicUsize,
}

// SAFETY: mapped staging memory is immutable to readers while a lease is
// published; the owning capture thread never mutates or unmaps it until the
// lease is unique again.
unsafe impl Send for MappedLease {}
unsafe impl Sync for MappedLease {}

impl MappedLease {
    pub fn new() -> Self {
        Self {
            data: AtomicPtr::new(ptr::null_mut()),
            len: AtomicUsize::new(0),
        }
    }

    /// Publish the mapped address range on the capture thread before handing a
    /// snapshot to consumers.
    pub fn set_mapping(&self, data: *mut u8, len: usize) {
        self.data.store(data, Ordering::Release);
        self.len.store(len, Ordering::Release);
    }

    /// Clear the mapping after the capture thread has unmapped the texture and
    /// confirmed no snapshot references the lease.
    pub fn clear_mapping(&self) {
        self.data.store(ptr::null_mut(), Ordering::Release);
        self.len.store(0, Ordering::Release);
    }

    fn bytes(&self) -> &[u8] {
        let data = self.data.load(Ordering::Acquire);
        let len = self.len.load(Ordering::Acquire);
        if data.is_null() || len == 0 {
            return &[];
        }
        // SAFETY: the producer guarantees this mapped address range stays
        // allocated and immutable until every `Arc<MappedLease>` is dropped.
        unsafe { std::slice::from_raw_parts(data, len) }
    }
}

impl Default for MappedLease {
    fn default() -> Self {
        Self::new()
    }
}

/// A captured frame view over a producer-owned CPU-mapped buffer. `row_pitch`
/// is the producer's bytes per row and may exceed `width * 4`.
#[derive(Clone, Debug)]
pub struct MappedFrame {
    lease: Arc<MappedLease>,
    pub width: u32,
    pub height: u32,
    pub row_pitch: usize,
    len: usize,
}

impl MappedFrame {
    pub fn new(
        lease: Arc<MappedLease>,
        width: u32,
        height: u32,
        row_pitch: usize,
        len: usize,
    ) -> Self {
        Self {
            lease,
            width,
            height,
            row_pitch,
            len,
        }
    }

    /// Raw mapped bytes, including any row padding.
    pub fn raw_bytes(&self) -> &[u8] {
        let bytes = self.lease.bytes();
        if bytes.len() < self.len {
            return &[];
        }
        &bytes[..self.len]
    }
}

#[derive(Clone, Debug)]
pub enum FramePixels {
    Bgra(Arc<Frame>),
    Mapped(MappedFrame),
}

impl FramePixels {
    pub fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Bgra(frame) => (frame.width, frame.height),
            Self::Mapped(frame) => (frame.width, frame.height),
        }
    }
}

#[derive(Clone, Debug)]
pub struct FrameSnapshot {
    pub sequence: u64,
    pub captured_at: Instant,
    pub pixels: FramePixels,
}

impl FrameSnapshot {
    /// Return elapsed time since capture using the same monotonic clock domain.
    pub fn age_at(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.captured_at)
    }
}

#[derive(Debug)]
struct State {
    latest: Option<FrameSnapshot>,
    next_sequence: u64,
    closed: bool,
    sequence_observers: Vec<Arc<AtomicU64>>,
}

/// A single-slot, latest-frame handoff between capture and media consumers.
///
/// The configured pixel limit is checked before accepting a frame. The mailbox
/// itself retains at most one frame; consumers should release snapshots after
/// encoding to keep their own memory use bounded as well.
pub struct LatestFrameMailbox {
    max_pixels: u64,
    state: Mutex<State>,
    changed: Condvar,
    /// Dedicated condvar so publication wakeups never wake blocked close waiters.
    closed_changed: Condvar,
}

impl LatestFrameMailbox {
    pub fn new(max_pixels: u64) -> Self {
        assert!(max_pixels > 0, "maximum frame pixels must be positive");
        Self {
            max_pixels,
            state: Mutex::new(State {
                latest: None,
                next_sequence: 1,
                closed: false,
                sequence_observers: Vec::new(),
            }),
            changed: Condvar::new(),
            closed_changed: Condvar::new(),
        }
    }

    pub fn publish(&self, frame: Frame, captured_at: Instant) -> Result<u64, FramePublishError> {
        let pixels = u64::from(frame.width) * u64::from(frame.height);
        if pixels == 0 {
            return Err(FramePublishError::EmptyFrame);
        }
        if pixels > self.max_pixels {
            return Err(FramePublishError::TooManyPixels {
                actual: pixels,
                maximum: self.max_pixels,
            });
        }
        let expected = usize::try_from(pixels)
            .ok()
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(FramePublishError::InvalidBufferLength {
                expected: usize::MAX,
                actual: frame.bgra.len(),
            })?;
        if frame.bgra.len() != expected {
            return Err(FramePublishError::InvalidBufferLength {
                expected,
                actual: frame.bgra.len(),
            });
        }
        self.publish_pixels(FramePixels::Bgra(Arc::new(frame)), captured_at)
    }

    /// Publish a frame backed by a producer-owned mapped staging buffer. The
    /// producer keeps the raw pixels valid until the snapshot is released.
    pub fn publish_mapped(
        &self,
        frame: MappedFrame,
        captured_at: Instant,
    ) -> Result<u64, FramePublishError> {
        let pixels = u64::from(frame.width) * u64::from(frame.height);
        if pixels == 0 {
            return Err(FramePublishError::EmptyFrame);
        }
        if pixels > self.max_pixels {
            return Err(FramePublishError::TooManyPixels {
                actual: pixels,
                maximum: self.max_pixels,
            });
        }
        let row_bytes = usize::try_from(frame.width)
            .ok()
            .and_then(|width| width.checked_mul(4))
            .ok_or(FramePublishError::InvalidBufferLength {
                expected: usize::MAX,
                actual: frame.len,
            })?;
        let expected = row_bytes.checked_mul(frame.height as usize).ok_or(
            FramePublishError::InvalidBufferLength {
                expected: usize::MAX,
                actual: frame.len,
            },
        )?;
        let mapped_len = row_bytes
            .checked_mul(frame.height as usize)
            .map(|_| frame.len)
            .unwrap_or(0);
        if frame.row_pitch < row_bytes
            || frame
                .row_pitch
                .checked_mul(frame.height as usize)
                .is_none_or(|len| len != frame.len)
            || frame.raw_bytes().len() != frame.len
        {
            return Err(FramePublishError::InvalidBufferLength {
                expected,
                actual: mapped_len,
            });
        }
        self.publish_pixels(FramePixels::Mapped(frame), captured_at)
    }

    fn publish_pixels(
        &self,
        pixels: FramePixels,
        captured_at: Instant,
    ) -> Result<u64, FramePublishError> {
        let evicted = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.closed {
                return Err(FramePublishError::Closed);
            }
            let sequence = state.next_sequence;
            let Some(next_sequence) = sequence.checked_add(1) else {
                return Err(FramePublishError::SequenceExhausted);
            };
            state.next_sequence = next_sequence;
            let evicted = state.latest.replace(FrameSnapshot {
                sequence,
                captured_at,
                pixels,
            });
            for observer in &state.sequence_observers {
                observer.store(sequence, Ordering::Release);
            }
            (sequence, evicted)
        };
        // Notify waiters and drop any evicted frame outside the mutex.
        self.changed.notify_all();
        drop(evicted.1);
        Ok(evicted.0)
    }

    pub fn latest(&self) -> Option<FrameSnapshot> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .latest
            .clone()
    }

    /// Latest frame `(sequence, captured_at)` without cloning the pixel
    /// payload, or `None` when closed or no frame has been published. One
    /// lock serves both the closed check and the freshness fields.
    pub fn latest_freshness(&self) -> Option<(u64, Instant)> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.closed {
            return None;
        }
        state
            .latest
            .as_ref()
            .map(|snapshot| (snapshot.sequence, snapshot.captured_at))
    }

    /// Wait for a frame newer than `after_sequence`, returning `None` on timeout
    /// or after shutdown. Intermediate frames are intentionally overwritten.
    pub fn wait_after(&self, after_sequence: u64, timeout: Duration) -> Option<FrameSnapshot> {
        let deadline = Instant::now().checked_add(timeout)?;
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(snapshot) = state.latest.as_ref()
                && snapshot.sequence > after_sequence
            {
                return Some(snapshot.clone());
            }
            if state.closed {
                return None;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            let (next_state, result) = self
                .changed
                .wait_timeout(state, remaining)
                .unwrap_or_else(PoisonError::into_inner);
            state = next_state;
            if result.timed_out() {
                return None;
            }
        }
    }

    /// Stop accepting frames and wake any waiting consumer.
    pub fn close(&self) {
        let evicted = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.closed = true;
            state.latest.take()
        };
        self.changed.notify_all();
        self.closed_changed.notify_all();
        drop(evicted);
    }

    /// Release a consumer's snapshot payload so a mapped lease can be
    /// reclaimed by its producer.
    pub fn recycle_pixels(&self, pixels: FramePixels) {
        drop(pixels);
    }

    /// Have every publication update `observer` with the new sequence number,
    /// avoiding a per-frame observer task. The current latest sequence is
    /// published immediately if a frame already exists.
    pub fn attach_sequence_observer(&self, observer: Arc<AtomicU64>) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let sequence = state
            .latest
            .as_ref()
            .map_or(0, |snapshot| snapshot.sequence);
        observer.store(sequence, Ordering::Release);
        if !state
            .sequence_observers
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &observer))
        {
            state.sequence_observers.push(observer);
        }
    }

    /// Block until the mailbox closes or `timeout` elapses. Returns `true`
    /// once closed. Used by blocking owners to avoid fixed-interval polling
    /// while retaining a cancellable upper bound.
    pub fn wait_closed_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now().checked_add(timeout);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if state.closed {
                return true;
            }
            let Some(deadline) = deadline else {
                return state.closed;
            };
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return state.closed;
            }
            let (next_state, _) = self
                .closed_changed
                .wait_timeout(state, remaining)
                .unwrap_or_else(PoisonError::into_inner);
            state = next_state;
        }
    }

    pub fn is_closed(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .closed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(width: u32, height: u32) -> Frame {
        Frame {
            width,
            height,
            bgra: vec![0x7f; width as usize * height as usize * 4],
        }
    }

    #[test]
    fn mailbox_overwrites_stale_frames_and_keeps_monotonic_sequence() {
        let mailbox = LatestFrameMailbox::new(16);
        let first_time = Instant::now();
        let first = mailbox.publish(frame(2, 2), first_time).unwrap();
        let second_time = Instant::now();
        let second = mailbox.publish(frame(1, 1), second_time).unwrap();

        assert_eq!(first, 1);
        assert_eq!(second, 2);
        let snapshot = mailbox.wait_after(first, Duration::ZERO).unwrap();
        assert_eq!(snapshot.sequence, second);
        assert_eq!(snapshot.captured_at, second_time);
        assert_eq!(snapshot.pixels.dimensions(), (1, 1));
        assert_eq!(snapshot.age_at(second_time), Duration::ZERO);
    }

    #[test]
    fn invalid_frame_is_rejected_without_replacing_latest() {
        let mailbox = LatestFrameMailbox::new(16);
        mailbox.publish(frame(1, 1), Instant::now()).unwrap();
        let error = mailbox
            .publish(
                Frame {
                    width: 2,
                    height: 2,
                    bgra: vec![0; 4],
                },
                Instant::now(),
            )
            .unwrap_err();
        assert_eq!(
            error,
            FramePublishError::InvalidBufferLength {
                expected: 16,
                actual: 4
            }
        );
        assert_eq!(mailbox.latest().unwrap().sequence, 1);
    }

    #[test]
    fn latest_freshness_tracks_sequence_and_shutdown() {
        let mailbox = LatestFrameMailbox::new(16);
        assert!(mailbox.latest_freshness().is_none());
        let captured_at = Instant::now();
        let sequence = mailbox.publish(frame(1, 1), captured_at).unwrap();
        assert_eq!(mailbox.latest_freshness(), Some((sequence, captured_at)));
        mailbox.close();
        assert!(mailbox.latest_freshness().is_none());
    }

    #[test]
    fn pixel_limit_and_shutdown_are_enforced() {
        let mailbox = LatestFrameMailbox::new(3);
        assert_eq!(
            mailbox.publish(frame(2, 2), Instant::now()),
            Err(FramePublishError::TooManyPixels {
                actual: 4,
                maximum: 3
            })
        );
        mailbox.close();
        assert!(mailbox.latest().is_none());
        assert_eq!(
            mailbox.publish(frame(1, 1), Instant::now()),
            Err(FramePublishError::Closed)
        );
        assert!(mailbox.wait_after(0, Duration::from_millis(1)).is_none());
    }

    #[test]
    fn multiple_sequence_observers_receive_every_publication() {
        let mailbox = LatestFrameMailbox::new(16);
        let first = Arc::new(AtomicU64::new(0));
        let second = Arc::new(AtomicU64::new(0));
        mailbox.attach_sequence_observer(Arc::clone(&first));
        mailbox.attach_sequence_observer(Arc::clone(&second));
        // Re-attaching an existing observer must not duplicate or lose it.
        mailbox.attach_sequence_observer(Arc::clone(&first));
        let sequence = mailbox.publish(frame(1, 1), Instant::now()).unwrap();
        assert_eq!(first.load(Ordering::Acquire), sequence);
        assert_eq!(second.load(Ordering::Acquire), sequence);
        let third = Arc::new(AtomicU64::new(0));
        mailbox.attach_sequence_observer(Arc::clone(&third));
        assert_eq!(third.load(Ordering::Acquire), sequence);
    }
}
