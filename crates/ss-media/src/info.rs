//! What a file holds: its streams, chapters and attachments, and the colour and HDR
//! description of video, as plain Rust types copied out of FFmpeg.

use crate::ffi;

/// A file, as opened.
#[derive(Debug, Clone, Default)]
pub struct MediaInfo {
    /// Seconds, if the container knows.
    pub duration: Option<f64>,
    /// Where the file's timeline starts, in seconds (often 0; MPEG-TS can start anywhere).
    pub start_time: Option<f64>,
    /// FFmpeg's demuxer names, such as "matroska,webm" and "Matroska / WebM".
    pub format_name: String,
    pub format_long_name: String,
    /// Bits per second, if known.
    pub bit_rate: Option<u64>,
    pub title: Option<String>,
    pub streams: Vec<StreamInfo>,
    pub chapters: Vec<Chapter>,
    pub attachments: Vec<Attachment>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum StreamKind {
    Video,
    Audio,
    Subtitle,
    /// Data, attachments (see [`MediaInfo::attachments`]) and anything else.
    #[default]
    Other,
}

#[derive(Debug, Clone, Default)]
pub struct StreamInfo {
    /// The stream's index in the file, as [`crate::Packet::stream`] gives it.
    pub index: usize,
    pub kind: StreamKind,
    /// FFmpeg's names, such as "hevc" and "H.265 / HEVC (High Efficiency Video Coding)".
    pub codec: String,
    pub codec_long_name: String,
    /// Such as "Main 10" or "High 4:4:4 Predictive".
    pub profile: Option<String>,
    /// The language tag as the file has it (usually ISO 639-2, such as "eng" or "jpn").
    pub language: Option<String>,
    pub title: Option<String>,
    pub disposition: Disposition,
    /// Seconds.
    pub duration: Option<f64>,
    pub bit_rate: Option<u64>,
    pub video: Option<VideoInfo>,
    pub audio: Option<AudioInfo>,
    pub subtitle: Option<SubtitleInfo>,
}

/// The flags a file sets on a stream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Disposition {
    pub default: bool,
    pub forced: bool,
    pub hearing_impaired: bool,
    pub visual_impaired: bool,
    pub commentary: bool,
    /// A video stream that's only a picture (cover art).
    pub attached_pic: bool,
}

impl Disposition {
    pub(crate) fn from_bits(bits: u32) -> Self {
        Self {
            default: bits & ffi::DISP_DEFAULT != 0,
            forced: bits & ffi::DISP_FORCED != 0,
            hearing_impaired: bits & ffi::DISP_HEARING_IMPAIRED != 0,
            visual_impaired: bits & ffi::DISP_VISUAL_IMPAIRED != 0,
            commentary: bits & ffi::DISP_COMMENT != 0,
            attached_pic: bits & ffi::DISP_ATTACHED_PIC != 0,
        }
    }
}

/// A ratio as FFmpeg keeps it: frame rates, aspect ratios.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rational {
    pub num: i32,
    pub den: i32,
}

impl Rational {
    pub fn new(num: i32, den: i32) -> Self {
        Self { num, den }
    }

    /// As a number, if it's a real one (FFmpeg uses 0/0 and 0/1 for "unknown").
    pub fn to_f64(self) -> Option<f64> {
        (self.num != 0 && self.den != 0).then(|| self.num as f64 / self.den as f64)
    }
}

#[derive(Debug, Clone, Default)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    /// The shape of a pixel (1:1 for square, or 0/1 if not given).
    pub sample_aspect_ratio: Rational,
    pub avg_frame_rate: Rational,
    /// The lowest rate that represents all timestamps exactly (FFmpeg's r_frame_rate).
    pub r_frame_rate: Rational,
    /// FFmpeg's name for the decoded format, such as "yuv420p10le".
    pub pixel_format: Option<String>,
    pub bit_depth: Option<u8>,
    /// Chroma subsampling, such as "4:2:0" (or "RGB", "monochrome").
    pub chroma_subsampling: Option<String>,
    pub colour: Colour,
    pub field_order: FieldOrder,
    /// Degrees to turn the picture clockwise for display (from the display matrix).
    pub rotation: Option<f64>,
    pub hdr: HdrMetadata,
    pub dolby_vision: Option<DolbyVision>,
    /// HDR10+ metadata at the stream level. Most files carry it per frame instead (see
    /// [`crate::VideoFrame::hdr10plus`]), so `false` here proves nothing.
    pub hdr10plus: bool,
}

#[derive(Debug, Clone, Default)]
pub struct AudioInfo {
    pub sample_rate: u32,
    pub channels: u32,
    /// FFmpeg's description, such as "stereo" or "5.1(side)".
    pub channel_layout: String,
}

#[derive(Debug, Clone, Default)]
pub struct SubtitleInfo {
    /// PGS, VobSub, DVB: pictures, rather than text for libass.
    pub bitmap: bool,
    pub text: bool,
    /// The canvas bitmaps are placed on, if the stream says.
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Chapter {
    /// Seconds.
    pub start: f64,
    pub end: f64,
    pub title: Option<String>,
}

/// A file carried in the container: fonts, mostly, in MKVs (which libass needs).
#[derive(Debug, Clone)]
pub struct Attachment {
    pub stream: usize,
    pub filename: Option<String>,
    pub mime: Option<String>,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FieldOrder {
    #[default]
    Unknown,
    Progressive,
    /// Interlaced, top field coded and shown first.
    TopFirst,
    BottomFirst,
    /// Interlaced, top field coded first, bottom shown first.
    TopCodedBottomFirst,
    BottomCodedTopFirst,
}

impl FieldOrder {
    pub(crate) fn from_ffmpeg(v: i32) -> Self {
        match v {
            1 => Self::Progressive,
            2 => Self::TopFirst,
            3 => Self::BottomFirst,
            4 => Self::TopCodedBottomFirst,
            5 => Self::BottomCodedTopFirst,
            _ => Self::Unknown,
        }
    }

    pub fn interlaced(self) -> bool {
        !matches!(self, Self::Unknown | Self::Progressive)
    }
}

/// H.273 code points (which FFmpeg's colour enums are) for the values that matter most.
pub mod h273 {
    pub mod matrix {
        pub const RGB: u8 = 0;
        pub const BT709: u8 = 1;
        pub const UNSPECIFIED: u8 = 2;
        pub const FCC: u8 = 4;
        pub const BT470BG: u8 = 5;
        pub const SMPTE170M: u8 = 6;
        pub const SMPTE240M: u8 = 7;
        pub const YCGCO: u8 = 8;
        pub const BT2020_NCL: u8 = 9;
        pub const BT2020_CL: u8 = 10;
        pub const ICTCP: u8 = 14;
    }
    pub mod primaries {
        pub const BT709: u8 = 1;
        pub const UNSPECIFIED: u8 = 2;
        pub const BT470M: u8 = 4;
        pub const BT470BG: u8 = 5;
        pub const SMPTE170M: u8 = 6;
        pub const BT2020: u8 = 9;
        pub const SMPTE432: u8 = 12;
    }
    pub mod transfer {
        pub const BT709: u8 = 1;
        pub const UNSPECIFIED: u8 = 2;
        pub const SMPTE170M: u8 = 6;
        pub const LINEAR: u8 = 8;
        pub const IEC61966_2_1: u8 = 13;
        pub const BT2020_10: u8 = 14;
        pub const BT2020_12: u8 = 15;
        pub const SMPTE2084: u8 = 16;
        pub const ARIB_STD_B67: u8 = 18;
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ColourRange {
    #[default]
    Unspecified,
    /// "TV" or "MPEG" range: 16-235 (and 16-240 for chroma) at 8 bits.
    Limited,
    /// "PC" or "JPEG" range.
    Full,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ChromaLocation {
    #[default]
    Unspecified,
    /// MPEG-2/4 and H.264's default for 4:2:0: co-sited horizontally, between lines.
    Left,
    /// MPEG-1 and JPEG.
    Center,
    /// BT.2020 and 4:2:2.
    TopLeft,
    Top,
    BottomLeft,
    Bottom,
}

/// How to read a picture's colours. The first three are raw H.273 code points (see [`h273`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Colour {
    pub matrix: u8,
    pub primaries: u8,
    pub transfer: u8,
    pub range: ColourRange,
    pub chroma_location: ChromaLocation,
}

impl Default for Colour {
    fn default() -> Self {
        Self {
            matrix: h273::matrix::UNSPECIFIED,
            primaries: h273::primaries::UNSPECIFIED,
            transfer: h273::transfer::UNSPECIFIED,
            range: ColourRange::Unspecified,
            chroma_location: ChromaLocation::Unspecified,
        }
    }
}

impl Colour {
    pub(crate) fn from_ffmpeg(c: &ffi::ssm_colour) -> Self {
        // Out-of-range values (FFmpeg's own extensions past 255 don't exist) become
        // "unspecified", so they're never mistaken for a real code point.
        let code = |v: i32, unspecified: u8| u8::try_from(v).unwrap_or(unspecified);
        Self {
            matrix: code(c.matrix, h273::matrix::UNSPECIFIED),
            primaries: code(c.primaries, h273::primaries::UNSPECIFIED),
            transfer: code(c.transfer, h273::transfer::UNSPECIFIED),
            range: match c.range {
                1 => ColourRange::Limited,
                2 => ColourRange::Full,
                _ => ColourRange::Unspecified,
            },
            chroma_location: match c.chroma_location {
                1 => ChromaLocation::Left,
                2 => ChromaLocation::Center,
                3 => ChromaLocation::TopLeft,
                4 => ChromaLocation::Top,
                5 => ChromaLocation::BottomLeft,
                6 => ChromaLocation::Bottom,
                _ => ChromaLocation::Unspecified,
            },
        }
    }

    /// The matrix to decode with: the one given, or for an unspecified one the usual
    /// guess (BT.709 for HD, BT.601 for SD, as players and FFmpeg's filters assume).
    pub fn effective_matrix(&self, width: u32, height: u32) -> u8 {
        match self.matrix {
            h273::matrix::UNSPECIFIED | 3 => {
                if width > 1024 || height > 576 {
                    h273::matrix::BT709
                } else {
                    h273::matrix::SMPTE170M
                }
            }
            m => m,
        }
    }

    /// Unspecified range is limited, as it is for nearly all video.
    pub fn is_full_range(&self) -> bool {
        self.range == ColourRange::Full
    }

    /// PQ (HDR10, Dolby Vision) or HLG.
    pub fn is_hdr(&self) -> bool {
        matches!(self.transfer, h273::transfer::SMPTE2084 | h273::transfer::ARIB_STD_B67)
    }

    /// A short name for the matrix, for readouts.
    pub fn matrix_name(&self) -> &'static str {
        match self.matrix {
            h273::matrix::RGB => "RGB",
            h273::matrix::BT709 => "BT.709",
            h273::matrix::UNSPECIFIED => "unspecified",
            h273::matrix::FCC => "FCC",
            h273::matrix::BT470BG | h273::matrix::SMPTE170M => "BT.601",
            h273::matrix::SMPTE240M => "SMPTE 240M",
            h273::matrix::YCGCO => "YCgCo",
            h273::matrix::BT2020_NCL => "BT.2020",
            h273::matrix::BT2020_CL => "BT.2020 (constant luminance)",
            h273::matrix::ICTCP => "ICtCp",
            _ => "other",
        }
    }

    /// A short name for the transfer function.
    pub fn transfer_name(&self) -> &'static str {
        match self.transfer {
            h273::transfer::BT709
            | h273::transfer::SMPTE170M
            | h273::transfer::BT2020_10
            | h273::transfer::BT2020_12 => "SDR (BT.709)",
            h273::transfer::UNSPECIFIED => "unspecified",
            h273::transfer::LINEAR => "linear",
            h273::transfer::IEC61966_2_1 => "sRGB",
            h273::transfer::SMPTE2084 => "PQ",
            h273::transfer::ARIB_STD_B67 => "HLG",
            _ => "other",
        }
    }
}

/// Static HDR metadata: from the stream (codec parameters) or from a frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HdrMetadata {
    pub mastering: Option<MasteringDisplay>,
    pub light_level: Option<ContentLightLevel>,
}

/// SMPTE ST 2086: the display the video was mastered on.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MasteringDisplay {
    /// Red, green and blue, as CIE 1931 x, y.
    pub primaries: Option<[[f64; 2]; 3]>,
    pub white_point: Option<[f64; 2]>,
    /// Minimum and maximum, cd/m².
    pub luminance: Option<(f64, f64)>,
}

/// CTA-861.3: MaxCLL and MaxFALL, cd/m².
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContentLightLevel {
    pub max_cll: u32,
    pub max_fall: u32,
}

impl HdrMetadata {
    pub(crate) fn from_ffmpeg(h: &ffi::ssm_hdr) -> Self {
        let mastering = (h.has_primaries != 0 || h.has_luminance != 0).then(|| MasteringDisplay {
            primaries: (h.has_primaries != 0).then_some(h.primaries),
            white_point: (h.has_primaries != 0).then_some(h.white),
            luminance: (h.has_luminance != 0).then_some((h.min_luminance, h.max_luminance)),
        });
        let light_level =
            (h.has_light_level != 0).then_some(ContentLightLevel { max_cll: h.max_cll, max_fall: h.max_fall });
        Self { mastering, light_level }
    }

    pub fn is_empty(&self) -> bool {
        self.mastering.is_none() && self.light_level.is_none()
    }
}

/// A Dolby Vision configuration record (dvcC/dvvC), as the container has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DolbyVision {
    pub profile: u8,
    pub level: u8,
    pub rpu: bool,
    pub enhancement_layer: bool,
    pub base_layer: bool,
    /// What the base layer is without Dolby Vision: 1 HDR10, 2 SDR, 4 HLG, 0 nothing
    /// usable (profile 5).
    pub compatibility_id: u8,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_from_ffmpeg() {
        let c = Colour::from_ffmpeg(&ffi::ssm_colour {
            matrix: 9,
            primaries: 9,
            transfer: 16,
            range: 1,
            chroma_location: 3,
        });
        assert_eq!(c.matrix, h273::matrix::BT2020_NCL);
        assert_eq!(c.primaries, h273::primaries::BT2020);
        assert_eq!(c.transfer, h273::transfer::SMPTE2084);
        assert_eq!(c.range, ColourRange::Limited);
        assert_eq!(c.chroma_location, ChromaLocation::TopLeft);
        assert!(c.is_hdr());
        assert!(!c.is_full_range());
        assert_eq!(c.matrix_name(), "BT.2020");
        assert_eq!(c.transfer_name(), "PQ");

        let odd = Colour::from_ffmpeg(&ffi::ssm_colour {
            matrix: 999,
            primaries: -1,
            transfer: 2,
            range: 7,
            chroma_location: 0,
        });
        assert_eq!(odd, Colour::default());
    }

    #[test]
    fn guesses_an_unspecified_matrix_by_size() {
        let c = Colour::default();
        assert_eq!(c.effective_matrix(1920, 1080), h273::matrix::BT709);
        assert_eq!(c.effective_matrix(1280, 720), h273::matrix::BT709);
        assert_eq!(c.effective_matrix(720, 576), h273::matrix::SMPTE170M);
        assert_eq!(c.effective_matrix(640, 480), h273::matrix::SMPTE170M);
        let given = Colour { matrix: h273::matrix::BT709, ..c };
        assert_eq!(given.effective_matrix(720, 480), h273::matrix::BT709);
    }

    #[test]
    fn hdr_metadata_from_ffmpeg() {
        let mut h: ffi::ssm_hdr = ffi::zeroed();
        assert!(HdrMetadata::from_ffmpeg(&h).is_empty());
        h.has_luminance = 1;
        h.min_luminance = 0.005;
        h.max_luminance = 1000.0;
        h.has_light_level = 1;
        h.max_cll = 1000;
        h.max_fall = 400;
        let m = HdrMetadata::from_ffmpeg(&h);
        let mastering = m.mastering.unwrap();
        assert_eq!(mastering.luminance, Some((0.005, 1000.0)));
        assert_eq!(mastering.primaries, None);
        assert_eq!(m.light_level, Some(ContentLightLevel { max_cll: 1000, max_fall: 400 }));
    }

    #[test]
    fn field_orders() {
        assert_eq!(FieldOrder::from_ffmpeg(1), FieldOrder::Progressive);
        assert!(FieldOrder::from_ffmpeg(2).interlaced());
        assert!(!FieldOrder::from_ffmpeg(0).interlaced());
        assert_eq!(FieldOrder::from_ffmpeg(42), FieldOrder::Unknown);
    }

    #[test]
    fn dispositions() {
        let d = Disposition::from_bits(ffi::DISP_DEFAULT | ffi::DISP_COMMENT);
        assert!(d.default && d.commentary && !d.forced && !d.attached_pic);
    }
}
