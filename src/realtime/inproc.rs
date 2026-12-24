//! Compact little-endian binary frame codec for in-process observation transfer.
//!
//! Layout (32-byte fixed header + raw JPEG payload + optional WAV payload):
//!
//! | Offset | Size | Field           | Notes                                       |
//! |--------|------|-----------------|---------------------------------------------|
//! | 0      | 4    | `magic`         | `b"MCIF"`                                   |
//! | 4      | 1    | `version`       | `1`                                         |
//! | 5      | 1    | `flags`         | bit 0: `has_audio`, bit 1: `is_keyframe`    |
//! | 6      | 2    | `reserved`      | `0`                                         |
//! | 8      | 8    | `seq`           | Observation sequence number                 |
//! | 16     | 2    | `width`         | Encoded JPEG width in pixels                |
//! | 18     | 2    | `height`        | Encoded JPEG height in pixels               |
//! | 20     | 2    | `source_width`  | Source capture width in pixels              |
//! | 22     | 2    | `source_height` | Source capture height in pixels             |
//! | 24     | 4    | `jpeg_len`      | Byte length of raw JPEG payload             |
//! | 28     | 4    | `audio_len`     | Byte length of optional WAV payload (or 0)  |

/// Magic bytes identifying a MultiCU in-process frame.
pub const INPROC_MAGIC: [u8; 4] = *b"MCIF";
/// Current wire format version.
pub const INPROC_VERSION: u8 = 1;
/// Fixed header size in bytes.
pub const INPROC_HEADER_LEN: usize = 32;

/// Flag bit indicating that an optional WAV audio payload is present.
pub const FLAG_HAS_AUDIO: u8 = 1 << 0;
/// Flag bit indicating that this frame is a keyframe / full refresh.
pub const FLAG_IS_KEYFRAME: u8 = 1 << 1;

/// Errors returned by [`InprocFrameView::decode`] or [`InprocFrameView::encode_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InprocCodecError {
    TruncatedHeader { actual: usize },
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u8),
    InvalidAudioFlag { has_audio: bool, audio_len: u32 },
    TruncatedPayload { expected: usize, actual: usize },
    LengthOverflow,
}

impl std::fmt::Display for InprocCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TruncatedHeader { actual } => {
                write!(
                    f,
                    "inproc frame header truncated: got {actual} bytes, need {INPROC_HEADER_LEN}"
                )
            }
            Self::InvalidMagic(magic) => write!(f, "invalid inproc frame magic: {magic:?}"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported inproc frame version: {version}")
            }
            Self::InvalidAudioFlag {
                has_audio,
                audio_len,
            } => write!(
                f,
                "inconsistent inproc audio flag (has_audio={has_audio}, audio_len={audio_len})"
            ),
            Self::TruncatedPayload { expected, actual } => {
                write!(
                    f,
                    "inproc frame payload truncated: got {actual} bytes, need {expected}"
                )
            }
            Self::LengthOverflow => write!(f, "inproc frame payload length exceeds u32"),
        }
    }
}

impl std::error::Error for InprocCodecError {}

/// Zero-copy borrowed view of one compact binary observation frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InprocFrameView<'a> {
    pub seq: u64,
    pub flags: u8,
    pub width: u16,
    pub height: u16,
    pub source_width: u16,
    pub source_height: u16,
    pub jpeg: &'a [u8],
    pub audio_wav: Option<&'a [u8]>,
}

impl<'a> InprocFrameView<'a> {
    pub fn has_audio(&self) -> bool {
        self.flags & FLAG_HAS_AUDIO != 0
    }

    pub fn is_keyframe(&self) -> bool {
        self.flags & FLAG_IS_KEYFRAME != 0
    }

    /// Total encoded byte length (header + JPEG + optional WAV).
    pub fn encoded_len(&self) -> Result<usize, InprocCodecError> {
        let audio_len = self.audio_wav.map_or(0, <[u8]>::len);
        INPROC_HEADER_LEN
            .checked_add(self.jpeg.len())
            .and_then(|n| n.checked_add(audio_len))
            .ok_or(InprocCodecError::LengthOverflow)
    }

    /// Encode this frame into a reusable buffer, replacing its existing contents.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), InprocCodecError> {
        let jpeg_len =
            u32::try_from(self.jpeg.len()).map_err(|_| InprocCodecError::LengthOverflow)?;
        let audio_bytes = self.audio_wav.unwrap_or(&[]);
        let audio_len =
            u32::try_from(audio_bytes.len()).map_err(|_| InprocCodecError::LengthOverflow)?;
        let total = self.encoded_len()?;

        let mut flags = self.flags & !FLAG_HAS_AUDIO;
        if audio_len > 0 {
            flags |= FLAG_HAS_AUDIO;
        }

        let mut header = [0u8; INPROC_HEADER_LEN];
        header[0..4].copy_from_slice(&INPROC_MAGIC);
        header[4] = INPROC_VERSION;
        header[5] = flags;
        // header[6..8] reserved = 0
        header[8..16].copy_from_slice(&self.seq.to_le_bytes());
        header[16..18].copy_from_slice(&self.width.to_le_bytes());
        header[18..20].copy_from_slice(&self.height.to_le_bytes());
        header[20..22].copy_from_slice(&self.source_width.to_le_bytes());
        header[22..24].copy_from_slice(&self.source_height.to_le_bytes());
        header[24..28].copy_from_slice(&jpeg_len.to_le_bytes());
        header[28..32].copy_from_slice(&audio_len.to_le_bytes());

        out.clear();
        out.reserve(total);
        out.extend_from_slice(&header);
        out.extend_from_slice(self.jpeg);
        if audio_len > 0 {
            out.extend_from_slice(audio_bytes);
        }
        Ok(())
    }

    /// Convenience helper that allocates a new `Vec<u8>` and encodes this frame.
    pub fn to_vec(&self) -> Result<Vec<u8>, InprocCodecError> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Zero-copy decode from a contiguous byte slice.
    pub fn decode(buf: &'a [u8]) -> Result<Self, InprocCodecError> {
        if buf.len() < INPROC_HEADER_LEN {
            return Err(InprocCodecError::TruncatedHeader { actual: buf.len() });
        }
        let magic: [u8; 4] = buf[0..4].try_into().expect("slice length checked");
        if magic != INPROC_MAGIC {
            return Err(InprocCodecError::InvalidMagic(magic));
        }
        let version = buf[4];
        if version != INPROC_VERSION {
            return Err(InprocCodecError::UnsupportedVersion(version));
        }
        let flags = buf[5];
        let seq = u64::from_le_bytes(buf[8..16].try_into().expect("slice length checked"));
        let width = u16::from_le_bytes(buf[16..18].try_into().expect("slice length checked"));
        let height = u16::from_le_bytes(buf[18..20].try_into().expect("slice length checked"));
        let source_width =
            u16::from_le_bytes(buf[20..22].try_into().expect("slice length checked"));
        let source_height =
            u16::from_le_bytes(buf[22..24].try_into().expect("slice length checked"));
        let jpeg_len = u32::from_le_bytes(buf[24..28].try_into().expect("slice length checked"));
        let audio_len = u32::from_le_bytes(buf[28..32].try_into().expect("slice length checked"));

        let has_audio = flags & FLAG_HAS_AUDIO != 0;
        if has_audio != (audio_len > 0) {
            return Err(InprocCodecError::InvalidAudioFlag {
                has_audio,
                audio_len,
            });
        }

        let jpeg_len_usize =
            usize::try_from(jpeg_len).map_err(|_| InprocCodecError::LengthOverflow)?;
        let audio_len_usize =
            usize::try_from(audio_len).map_err(|_| InprocCodecError::LengthOverflow)?;
        let expected = INPROC_HEADER_LEN
            .checked_add(jpeg_len_usize)
            .and_then(|n| n.checked_add(audio_len_usize))
            .ok_or(InprocCodecError::LengthOverflow)?;
        if buf.len() < expected {
            return Err(InprocCodecError::TruncatedPayload {
                expected,
                actual: buf.len(),
            });
        }

        let jpeg_start = INPROC_HEADER_LEN;
        let jpeg_end = jpeg_start + jpeg_len_usize;
        let jpeg = &buf[jpeg_start..jpeg_end];
        let audio_wav = if audio_len_usize > 0 {
            Some(&buf[jpeg_end..jpeg_end + audio_len_usize])
        } else {
            None
        };

        Ok(Self {
            seq,
            flags,
            width,
            height,
            source_width,
            source_height,
            jpeg,
            audio_wav,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_with_and_without_audio_and_reuses_buffer() {
        let mut buf = Vec::with_capacity(128);
        let jpeg = b"\xff\xd8\xff\xe0jpeg-data\xff\xd9";
        let wav = b"RIFF\x00\x00\x00\x00WAVE";

        let with_audio = InprocFrameView {
            seq: 42,
            flags: FLAG_IS_KEYFRAME,
            width: 320,
            height: 200,
            source_width: 1920,
            source_height: 1080,
            jpeg,
            audio_wav: Some(wav),
        };
        with_audio.encode_into(&mut buf).unwrap();
        let initial_ptr = buf.as_ptr();
        assert_eq!(buf.len(), INPROC_HEADER_LEN + jpeg.len() + wav.len());

        let decoded = InprocFrameView::decode(&buf).unwrap();
        assert_eq!(decoded.seq, 42);
        assert!(decoded.is_keyframe());
        assert!(decoded.has_audio());
        assert_eq!(decoded.width, 320);
        assert_eq!(decoded.height, 200);
        assert_eq!(decoded.source_width, 1920);
        assert_eq!(decoded.source_height, 1080);
        assert_eq!(decoded.jpeg, jpeg);
        assert_eq!(decoded.audio_wav, Some(&wav[..]));
        // Zero-copy check: borrowed slices point straight into `buf`.
        assert_eq!(
            decoded.jpeg.as_ptr() as usize,
            buf.as_ptr() as usize + INPROC_HEADER_LEN
        );

        let without_audio = InprocFrameView {
            seq: 43,
            flags: FLAG_HAS_AUDIO, // cleared automatically when audio_wav is None
            width: 320,
            height: 200,
            source_width: 1920,
            source_height: 1080,
            jpeg,
            audio_wav: None,
        };
        without_audio.encode_into(&mut buf).unwrap();
        assert_eq!(buf.as_ptr(), initial_ptr);

        let decoded2 = InprocFrameView::decode(&buf).unwrap();
        assert_eq!(decoded2.seq, 43);
        assert!(!decoded2.is_keyframe());
        assert!(!decoded2.has_audio());
        assert_eq!(decoded2.audio_wav, None);
        assert_eq!(decoded2.jpeg, jpeg);
    }

    #[test]
    fn rejects_invalid_headers_and_truncated_payloads() {
        assert_eq!(
            InprocFrameView::decode(&[0u8; 10]),
            Err(InprocCodecError::TruncatedHeader { actual: 10 })
        );

        let mut bad_magic = [0u8; INPROC_HEADER_LEN];
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert_eq!(
            InprocFrameView::decode(&bad_magic),
            Err(InprocCodecError::InvalidMagic(*b"NOPE"))
        );

        let mut bad_version = [0u8; INPROC_HEADER_LEN];
        bad_version[0..4].copy_from_slice(&INPROC_MAGIC);
        bad_version[4] = 99;
        assert_eq!(
            InprocFrameView::decode(&bad_version),
            Err(InprocCodecError::UnsupportedVersion(99))
        );

        let mut bad_audio_flag = [0u8; INPROC_HEADER_LEN];
        bad_audio_flag[0..4].copy_from_slice(&INPROC_MAGIC);
        bad_audio_flag[4] = INPROC_VERSION;
        bad_audio_flag[5] = FLAG_HAS_AUDIO;
        assert_eq!(
            InprocFrameView::decode(&bad_audio_flag),
            Err(InprocCodecError::InvalidAudioFlag {
                has_audio: true,
                audio_len: 0,
            })
        );

        let frame = InprocFrameView {
            seq: 1,
            flags: 0,
            width: 16,
            height: 16,
            source_width: 16,
            source_height: 16,
            jpeg: b"abcdef",
            audio_wav: None,
        };
        let encoded = frame.to_vec().unwrap();
        let truncated = &encoded[..encoded.len() - 1];
        assert_eq!(
            InprocFrameView::decode(truncated),
            Err(InprocCodecError::TruncatedPayload {
                expected: encoded.len(),
                actual: truncated.len(),
            })
        );
    }
}
