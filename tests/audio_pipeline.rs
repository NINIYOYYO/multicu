use multicu_computer_use::media::audio::{AudioError, AudioQueue, MAX_BLOCK_SAMPLES, PcmBlock};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn block(value: i16) -> PcmBlock {
    PcmBlock::new(vec![value; 960], Instant::now(), false).unwrap()
}

#[test]
fn pcm_queue_bounds_marks_loss_and_closes_without_draining_old_audio() {
    assert!(matches!(
        AudioQueue::new(0),
        Err(AudioError::InvalidCapacity)
    ));
    assert!(matches!(
        AudioQueue::new(33),
        Err(AudioError::InvalidCapacity)
    ));
    assert!(PcmBlock::new(vec![1], Instant::now(), false).is_err());
    assert!(PcmBlock::new(vec![1; MAX_BLOCK_SAMPLES + 2], Instant::now(), false).is_err());
    let queue = AudioQueue::new(2).unwrap();
    for n in 1..=3 {
        queue.push(block(n)).unwrap();
    }
    assert_eq!(queue.dropped_blocks(), 1);
    let next = queue.pop(Duration::ZERO).unwrap();
    assert_eq!(next.samples()[0], 2);
    assert!(next.discontinuity);
    queue.close();
    assert!(queue.pop(Duration::ZERO).is_none());
    assert_eq!(queue.push(block(4)), Err(AudioError::Closed));
}

#[test]
fn queue_recycles_finished_pcm_buffers_without_reallocating() {
    let queue = AudioQueue::new(2).unwrap();
    queue.push(block(1)).unwrap();
    let popped = queue.pop(Duration::ZERO).unwrap();
    let pointer = popped.samples().as_ptr();
    queue.recycle_buffer(popped.into_samples());
    let reused = queue.acquire_buffer(960);
    assert_eq!(reused.as_ptr(), pointer);
    assert_eq!(reused.len(), 960);
    assert!(reused.iter().all(|sample| *sample == 0));
    // Capacity and closed-queue bounds: closed queues stop pooling.
    queue.recycle_buffer(reused);
    queue.close();
    let fresh = queue.acquire_buffer(960);
    assert_eq!(fresh.len(), 960);
}

#[test]
fn queue_overwrite_acquire_reuses_and_resizes_without_zeroing() {
    let queue = AudioQueue::new(2).unwrap();
    queue.push(block(9)).unwrap();
    let popped = queue.pop(Duration::ZERO).unwrap();
    let pointer = popped.samples().as_ptr();
    queue.recycle_buffer(popped.into_samples());
    // Fully overwritten consumers skip the zero-fill pass and get the same buffer.
    let overwrite = queue.acquire_buffer_for_overwrite(960);
    assert_eq!(overwrite.as_ptr(), pointer);
    assert_eq!(overwrite.len(), 960);
    assert!(overwrite.iter().all(|sample| *sample == 9));
    queue.recycle_buffer(overwrite);
    let shorter = queue.acquire_buffer_for_overwrite(480);
    assert_eq!(shorter.as_ptr(), pointer);
    assert_eq!(shorter.len(), 480);
    queue.recycle_buffer(shorter);
    let grown = queue.acquire_buffer_for_overwrite(1_920);
    assert_eq!(grown.len(), 1_920);
}

#[test]
fn queue_pop_leaves_spare_buffer_pool_untouched() {
    let queue = AudioQueue::new(2).unwrap();
    let recycled = block(5);
    let pointer = recycled.samples().as_ptr();
    queue.recycle_buffer(recycled.into_samples());
    queue.push(block(6)).unwrap();
    // The playback worker's pop must not consume a spare buffer from the
    // recycling pool: that buffer belongs to capture/decode reuse.
    let popped = queue.pop(Duration::ZERO).expect("queued block");
    assert_eq!(popped.frames(), 480);
    let overwrite = queue.acquire_buffer_for_overwrite(960);
    assert_eq!(
        overwrite.as_ptr(),
        pointer,
        "pop() must leave the spare buffer in the pool"
    );
}

#[test]
fn queue_overflow_recycles_dropped_front_buffer_for_reuse() {
    let queue = AudioQueue::new(1).unwrap();
    let dropped = block(3);
    let pointer = dropped.samples().as_ptr();
    queue.push(dropped).unwrap();
    // Overflow drops the queued front block; its buffer returns to the pool.
    queue.push(block(4)).unwrap();
    assert_eq!(queue.dropped_blocks(), 1);
    let reused = queue.acquire_buffer(960);
    assert_eq!(reused.as_ptr(), pointer);
    assert_eq!(reused.len(), 960);
}

#[cfg(feature = "media-codecs")]
#[tokio::test]
async fn opus_sender_returns_pcm_buffers_for_capture_reuse() {
    use multicu_computer_use::media::realtime_audio::OpusPcmEncoder;
    let queue = AudioQueue::new(2).unwrap();
    let mut encoder = OpusPcmEncoder::new().unwrap();
    let block = PcmBlock::new(vec![17; 960], Instant::now(), false).unwrap();
    let pointer = block.samples().as_ptr();
    let mut packets = Vec::new();
    encoder.encode_into(&block, &mut packets).unwrap();
    assert!(!packets.is_empty());
    queue.recycle_buffer(block.into_samples());
    let reused = queue.acquire_buffer(960);
    assert_eq!(reused.as_ptr(), pointer);
    assert!(reused.iter().all(|sample| *sample == 0));
}

#[test]
fn queue_close_wakes_waiting_consumer() {
    let queue = Arc::new(AudioQueue::new(2).unwrap());
    let consumer_queue = queue.clone();
    let consumer = std::thread::spawn(move || consumer_queue.pop(Duration::from_secs(3)));
    queue.close();
    assert!(consumer.join().unwrap().is_none());
}

#[cfg(feature = "media-codecs")]
#[test]
fn recycled_decode_buffers_are_reused_across_packets() {
    use multicu_computer_use::media::realtime_audio::{OpusPcmEncoder, OpusPlaybackReceiver};
    let mut encoder = OpusPcmEncoder::new().unwrap();
    let block = PcmBlock::new(vec![0; 960], Instant::now(), false).unwrap();
    let packet = encoder.encode(&block).unwrap().pop().unwrap();
    let queue = Arc::new(AudioQueue::new(4).unwrap());
    let mut receiver = OpusPlaybackReceiver::new(queue.clone()).unwrap();

    // Decoding pushes the block into the playback queue; the playback worker
    // consumes it and returns its PCM buffer to the queue's spare pool.
    let (decoded, recycled) = receiver
        .push_rtp_block_with_recycled(0, &packet, Instant::now(), None)
        .unwrap();
    assert!(decoded);
    assert!(
        recycled.is_none(),
        "empty spare pool must not fabricate or steal a recycled buffer"
    );
    let played = queue.pop(Duration::ZERO).expect("decoded block queued");
    assert_eq!(played.frames(), 480);
    let played_pointer = played.samples().as_ptr();
    queue.recycle_buffer(played.into_samples());

    // The second decode reuses that pooled buffer without a fresh allocation
    // and the decoded block keeps the same backing pointer.
    let (decoded, _) = receiver
        .push_rtp_block_with_recycled(1, &packet, Instant::now(), None)
        .unwrap();
    assert!(decoded);
    let second = queue.pop(Duration::ZERO).expect("decoded block queued");
    assert_eq!(second.samples().as_ptr(), played_pointer);
    queue.recycle_buffer(second.into_samples());

    // A late/duplicate packet neither decodes nor touches queued blocks, and
    // hands the caller's buffer back unchanged.
    let spare = vec![0; 960];
    let spare_pointer = spare.as_ptr();
    let (late, returned) = receiver
        .push_rtp_block_with_recycled(1, &packet, Instant::now(), Some(spare))
        .unwrap();
    assert!(!late);
    let returned = returned.expect("caller recycled buffer returned");
    assert_eq!(returned.as_ptr(), spare_pointer);

    // Closed queue fails the push rather than silently dropping the block.
    queue.close();
    assert_eq!(
        receiver
            .push_rtp_block_with_recycled(2, &packet, Instant::now(), None)
            .unwrap_err(),
        AudioError::Closed
    );
}

#[cfg(feature = "media-codecs")]
#[test]
fn persistent_opus_reassembles_device_periods_and_filters_rtp_reordering() {
    use multicu_computer_use::media::realtime_audio::{OpusPcmEncoder, OpusPlaybackReceiver};
    let mut encoder = OpusPcmEncoder::new().unwrap();
    let mut packets = Vec::new();
    for period in 0..4 {
        let samples = (0..480)
            .map(|sample| {
                let frame = period * 240 + sample / 2;
                ((frame as f32 * std::f32::consts::TAU * 440.0 / 48_000.0).sin() * 12000.0) as i16
            })
            .collect();
        packets.extend(
            encoder
                .encode(&PcmBlock::new(samples, Instant::now(), false).unwrap())
                .unwrap(),
        );
    }
    assert_eq!(packets.len(), 2);
    // The sender-side in-place encode path must produce identical bytes to the
    // transactional `OpusEncoder::encode_into` path.
    {
        use opura::{
            celt::{FrameSize, input::InputRate},
            encoder::{EncodeOptions, OpusEncoder},
        };
        let mut transactional = OpusEncoder::new(InputRate::Khz48, 2).unwrap();
        let mut in_place = OpusEncoder::new(InputRate::Khz48, 2).unwrap();
        for period in 0..4 {
            let frame: Vec<i16> = (0..960)
                .map(|index| {
                    let position = period * 480 + index / 2;
                    ((position as f32 * std::f32::consts::TAU * 440.0 / 48_000.0).sin() * 12000.0)
                        as i16
                })
                .collect();
            let mut expected = Vec::with_capacity(160);
            transactional
                .encode_into(
                    FrameSize::Ms10,
                    &frame,
                    160,
                    EncodeOptions::default(),
                    &mut expected,
                )
                .unwrap();
            let mut actual = Vec::with_capacity(160);
            in_place
                .encode_into_in_place(
                    FrameSize::Ms10,
                    &frame,
                    160,
                    EncodeOptions::default(),
                    &mut actual,
                )
                .unwrap();
            assert_eq!(actual, expected);
        }
    }
    let queue = Arc::new(AudioQueue::new(4).unwrap());
    let mut receiver = OpusPlaybackReceiver::new(queue.clone()).unwrap();
    assert!(
        receiver
            .push_rtp(u16::MAX, &packets[0], Instant::now())
            .unwrap()
    );
    assert!(receiver.push_rtp(0, &packets[1], Instant::now()).unwrap());
    assert!(
        !receiver
            .push_rtp(u16::MAX, &packets[0], Instant::now())
            .unwrap()
    );
    let a = queue.pop(Duration::ZERO).unwrap();
    assert_eq!(a.frames(), 480);
    assert!(a.samples().iter().any(|value| value.unsigned_abs() > 100));
    assert!(!queue.pop(Duration::ZERO).unwrap().discontinuity);
    assert!(receiver.push_rtp(2, &packets[0], Instant::now()).unwrap());
    assert!(queue.pop(Duration::ZERO).unwrap().discontinuity);
    assert!(receiver.push_rtp(3, &[], Instant::now()).is_err());
    assert!(
        receiver
            .push_rtp(3, &vec![0; 1276], Instant::now())
            .is_err()
    );
    // The real-time receiver decodes in place; on a corrupt packet the decoder
    // is discarded by the caller, and the in-place path must match the
    // transactional `decode_into` output for every valid packet.
    {
        use opura::{
            decoder::OpusDecoder, silk::decoder::PcmChannels, silk::resampler::OutputRate,
        };
        let mut transactional = OpusDecoder::new(OutputRate::Khz48, PcmChannels::Stereo).unwrap();
        let mut in_place = OpusDecoder::new(OutputRate::Khz48, PcmChannels::Stereo).unwrap();
        let mut expected = vec![0i16; 1920];
        let mut actual = vec![0i16; 1920];
        for packet in &packets {
            let expected_len = transactional.decode_into(packet, &mut expected).unwrap();
            let actual_len = in_place.decode_into_in_place(packet, &mut actual).unwrap();
            assert_eq!(actual_len, expected_len);
            assert_eq!(actual[..actual_len], expected[..expected_len]);
        }
    }
}

#[cfg(windows)]
#[test]
#[ignore = "opens real Windows audio devices; run explicitly on an interactive endpoint"]
fn wasapi_capture_loopback_and_playback_start_and_cancel() {
    use multicu_computer_use::media::wasapi::{CaptureSource, WasapiWorker};
    let capture = Arc::new(AudioQueue::new(4).unwrap());
    let input = WasapiWorker::capture(CaptureSource::Microphone, capture.clone()).unwrap();
    let loopback = Arc::new(AudioQueue::new(4).unwrap());
    let output_capture = WasapiWorker::capture(CaptureSource::Loopback, loopback.clone()).unwrap();
    let output = Arc::new(AudioQueue::new(4).unwrap());
    let playback = WasapiWorker::playback(output.clone()).unwrap();
    output.push(block(0)).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    input.stop().unwrap();
    output_capture.stop().unwrap();
    playback.stop().unwrap();
    assert!(capture.is_closed());
    assert!(loopback.is_closed());
    assert!(output.is_closed());
}

#[cfg(all(windows, feature = "media-codecs"))]
#[test]
#[ignore = "plays an 880 Hz test tone through the default device and captures real WASAPI loopback"]
fn wasapi_render_loopback_opus_roundtrip_detects_tone() {
    use multicu_computer_use::media::{
        realtime_audio::{OpusPcmEncoder, OpusPlaybackReceiver},
        wasapi::{CaptureSource, WasapiWorker},
    };
    let capture_queue = Arc::new(AudioQueue::new(32).unwrap());
    let loopback = WasapiWorker::capture(CaptureSource::Loopback, capture_queue.clone()).unwrap();
    let output = Arc::new(AudioQueue::new(4).unwrap());
    let playback = WasapiWorker::playback(output.clone()).unwrap();
    let mut encoder = OpusPcmEncoder::new().unwrap();
    let decoded = Arc::new(AudioQueue::new(32).unwrap());
    let mut receiver = OpusPlaybackReceiver::new(decoded.clone()).unwrap();
    let started = Instant::now();
    let mut sequence = 0u16;
    let mut pcm = Vec::new();
    for period in 0..25 {
        let samples = (0..1920)
            .map(|sample| {
                let frame = period * 960 + sample / 2;
                ((frame as f32 * std::f32::consts::TAU * 880.0 / 48_000.0).sin() * 9000.0) as i16
            })
            .collect();
        output
            .push(PcmBlock::new(samples, Instant::now(), false).unwrap())
            .unwrap();
        std::thread::sleep(Duration::from_millis(20));
        while let Some(block) = capture_queue.pop(Duration::ZERO) {
            for packet in encoder.encode(&block).unwrap() {
                receiver
                    .push_rtp(sequence, &packet, Instant::now())
                    .unwrap();
                sequence = sequence.wrapping_add(1);
            }
        }
        while let Some(block) = decoded.pop(Duration::ZERO) {
            pcm.extend_from_slice(block.samples());
        }
    }
    let playback_stats = playback.stop().unwrap();
    let capture_stats = loopback.stop().unwrap();
    assert!(
        playback_stats.frames >= 4800,
        "render stats: {playback_stats:?}"
    );
    assert!(
        capture_stats.frames >= 4800,
        "loopback stats: {capture_stats:?}"
    );
    assert!(
        !pcm.is_empty(),
        "actual loopback audio crossed persistent Opus codecs"
    );
    let power = |frequency: f64| -> f64 {
        // Device periods can include silence between test writes. Integrating
        // window energies tolerates those phase changes without cancelling a
        // real tone across the entire half-second recording.
        pcm.as_chunks::<1920>()
            .0
            .iter()
            .map(|window| {
                let mut real = 0.0;
                let mut imaginary = 0.0;
                for (index, sample) in window.iter().step_by(2).enumerate() {
                    let angle = index as f64 * std::f64::consts::TAU * frequency / 48_000.0;
                    real += f64::from(*sample) * angle.cos();
                    imaginary += f64::from(*sample) * angle.sin();
                }
                (real * real + imaginary * imaginary) / window.len() as f64
            })
            .sum()
    };
    let tone = power(880.0);
    assert!(
        tone > 10.0 * power(500.0).max(power(1300.0)),
        "expected 880 Hz after real render/loopback/Opus; power {tone}, controls {} / {}, playback {playback_stats:?}, capture {capture_stats:?}",
        power(500.0),
        power(1300.0)
    );
    println!(
        "WASAPI loopback Opus probe: elapsed={:?}, PCM samples={}, playback={playback_stats:?}, capture={capture_stats:?}",
        started.elapsed(),
        pcm.len()
    );
}

#[cfg(feature = "media-codecs")]
#[test]
fn decode_never_consumes_queued_playback_blocks() {
    use multicu_computer_use::media::realtime_audio::{OpusPcmEncoder, OpusPlaybackReceiver};
    let mut encoder = OpusPcmEncoder::new().unwrap();
    let block = PcmBlock::new(vec![0; 960], Instant::now(), false).unwrap();
    let packet = encoder.encode(&block).unwrap().pop().unwrap();
    let queue = Arc::new(AudioQueue::new(8).unwrap());
    let mut receiver = OpusPlaybackReceiver::new(queue.clone()).unwrap();
    let mut recycled = None;
    for sequence in 0..5u16 {
        let (decoded, next) = receiver
            .push_rtp_block_with_recycled(sequence, &packet, Instant::now(), recycled)
            .unwrap();
        assert!(decoded);
        recycled = next;
    }
    // All decoded packets stay available to the playback worker.
    let mut frames = 0;
    while let Some(block) = queue.pop(Duration::ZERO) {
        frames += block.frames();
    }
    assert_eq!(frames, 5 * 480);
}

#[cfg(feature = "media-codecs")]
#[test]
fn push_block_and_take_recycled_returns_spare_not_queued_blocks() {
    let queue = Arc::new(AudioQueue::new(2).unwrap());
    let first = PcmBlock::new(vec![1; 960], Instant::now(), false).unwrap();
    let second = PcmBlock::new(vec![2; 960], Instant::now(), false).unwrap();
    let first_pointer = first.samples().as_ptr();
    // Nothing recycled yet: push keeps the block and hands back no spare.
    assert!(queue.push_block_and_take_recycled(first).unwrap().is_none());
    // The playback worker consumes the first block and recycles its buffer.
    let popped = queue.pop(Duration::ZERO).unwrap();
    assert_eq!(popped.samples().as_ptr(), first_pointer);
    queue.recycle_buffer(popped.into_samples());
    // Next push returns that spare buffer and leaves both blocks queued.
    let spare = queue
        .push_block_and_take_recycled(second)
        .unwrap()
        .expect("spare buffer returned");
    assert_eq!(spare.as_ptr(), first_pointer);
    let mut queued = Vec::new();
    while let Some(block) = queue.pop(Duration::ZERO) {
        queued.push(block.samples()[0]);
    }
    assert_eq!(queued, vec![2]);
}
