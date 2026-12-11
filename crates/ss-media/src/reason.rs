//! Why video is decoded on the CPU, in words for the GUI, from what the shim saw: how far
//! setting up the GPU decoder got, and what FFmpeg logged along the way.

use crate::ffi;

/// What's known about a decoder's attempt to use the GPU.
#[derive(Debug, Clone, Default)]
pub(crate) struct Facts {
    pub state: i32,
    /// For a failed device: FFmpeg's message for its error code.
    pub device_error: Option<String>,
    /// FFmpeg's codec name, such as "h264".
    pub codec: String,
    pub profile: Option<String>,
    /// The stream's decoded format, as "4:2:0" and bits, if known.
    pub chroma: Option<&'static str>,
    pub depth: Option<u8>,
    pub width: u32,
    pub height: u32,
    /// What FFmpeg logged (warnings and errors) while trying.
    pub messages: Vec<String>,
}

/// A codec's usual name, for people.
pub(crate) fn codec_name(codec: &str) -> String {
    match codec {
        "h264" => "H.264",
        "hevc" => "HEVC",
        "av1" => "AV1",
        "vp8" => "VP8",
        "vp9" => "VP9",
        "mpeg1video" => "MPEG-1",
        "mpeg2video" => "MPEG-2",
        "mpeg4" => "MPEG-4 Part 2",
        "vc1" => "VC-1",
        "wmv3" => "WMV 9",
        "mjpeg" => "Motion JPEG",
        "prores" => "ProRes",
        "dnxhd" => "DNxHD",
        "ffv1" => "FFV1",
        "vvc" => "VVC (H.266)",
        "theora" => "Theora",
        "h263" => "H.263",
        "msmpeg4v3" => "MS MPEG-4 v3 (DivX 3)",
        "rawvideo" => "uncompressed video",
        other => return other.to_uppercase(),
    }
    .to_string()
}

impl Facts {
    /// The video's kind, as specifically as known: "H.264 High 4:4:4 Predictive",
    /// "HEVC Rext (4:2:2 10-bit)", "VP9 Profile 2 (4:2:0 10-bit)".
    pub fn describe(&self) -> String {
        let codec = codec_name(&self.codec);
        let format = match (self.chroma, self.depth) {
            (Some(c), Some(d)) => Some(format!("{c} {d}-bit")),
            (Some(c), None) => Some(c.to_string()),
            (None, Some(d)) => Some(format!("{d}-bit")),
            (None, None) => None,
        };
        match (&self.profile, format) {
            // The profile's name says what matters already.
            (Some(p), _) if p.contains("4:") => format!("{codec} {p}"),
            (Some(p), Some(f)) => format!("{codec} {p} ({f})"),
            (Some(p), None) => format!("{codec} {p}"),
            (None, Some(f)) => format!("{codec} {f}"),
            (None, None) => codec,
        }
    }

    /// Why decoding isn't on the GPU, or None if it is (or may yet be).
    pub fn cpu_reason(&self, no_gpu: &str) -> Option<String> {
        Some(match self.state {
            ffi::HW_OFF => no_gpu.to_string(),
            ffi::HW_NO_CUDA if cfg!(target_os = "macos") => "this FFmpeg build has no VideoToolbox support".into(),
            ffi::HW_NO_CUDA => "this FFmpeg build can't decode on NVIDIA GPUs (it has no CUDA support)".into(),
            ffi::HW_NO_CONFIG => format!("FFmpeg has no GPU decoder for {}", codec_name(&self.codec)),
            ffi::HW_DEVICE_FAILED => {
                let detail = self.detail().or_else(|| self.device_error.clone());
                match detail {
                    Some(d) => format!("the GPU decoder failed to start: {d}"),
                    None => "the GPU decoder failed to start".into(),
                }
            }
            ffi::HW_NOT_OFFERED => format!("FFmpeg can't decode {} on the GPU", self.describe()),
            ffi::HW_INIT_FAILED => self.init_failure(),
            _ => return None,
        })
    }

    fn init_failure(&self) -> String {
        let all = self.messages.join("\n").to_ascii_lowercase();
        let has = |s: &str| all.contains(s);
        if has("cannot load") && (has("nvcuvid") || has("cuvid")) {
            return "the GPU decoder failed to start: the NVIDIA driver's video decoder (nvcuvid) couldn't be loaded"
                .into();
        }
        if has("cannot load") && (has("nvcuda") || has("libcuda")) {
            return "the GPU decoder failed to start: the NVIDIA driver's CUDA library couldn't be loaded".into();
        }
        if has("out_of_memory") || has("out of memory") {
            return "the GPU decoder failed to start: out of GPU memory".into();
        }
        if let Some(m) = self.find(&["not within range", "macroblock count", "too large", "exceeds"]) {
            return format!(
                "this GPU's video decoder can't do {} at {}x{} ({})",
                self.describe(),
                self.width,
                self.height,
                m.trim_end_matches('.')
            );
        }
        if has("lacking required capabilities") || has("not supported by") || has("unsupported by") {
            return format!("this GPU's video decoder can't do {}", self.describe());
        }
        if has("unsupported") {
            return format!("FFmpeg's GPU decoder doesn't support {}", self.describe());
        }
        match self.detail() {
            Some(d) => format!("the GPU decoder failed to start: {d}"),
            None => "the GPU decoder failed to start (FFmpeg didn't say why)".into(),
        }
    }

    /// The first message containing any of `needles` (case aside).
    fn find(&self, needles: &[&str]) -> Option<&str> {
        self.messages
            .iter()
            .find(|m| {
                let m = m.to_ascii_lowercase();
                needles.iter().any(|n| m.contains(n))
            })
            .map(String::as_str)
    }

    /// The most telling message: the first that isn't FFmpeg's generic "Failed setup for
    /// format cuda" (which follows every failure), else that one.
    fn detail(&self) -> Option<String> {
        let generic = |m: &str| m.contains("Failed setup for format") || m.contains("hwaccel initialisation returned");
        self.messages
            .iter()
            .find(|m| !generic(m))
            .or_else(|| self.messages.first())
            .map(|m| m.trim_end_matches('.').to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(state: i32, codec: &str, profile: Option<&str>, chroma: &'static str, depth: u8) -> Facts {
        Facts {
            state,
            codec: codec.into(),
            profile: profile.map(Into::into),
            chroma: Some(chroma),
            depth: Some(depth),
            width: 1920,
            height: 1080,
            ..Facts::default()
        }
    }

    fn with(mut f: Facts, messages: &[&str]) -> Facts {
        f.messages = messages.iter().map(|m| m.to_string()).collect();
        f
    }

    #[test]
    fn describes_the_video() {
        assert_eq!(
            facts(0, "h264", Some("High 4:4:4 Predictive"), "4:4:4", 8).describe(),
            "H.264 High 4:4:4 Predictive"
        );
        assert_eq!(facts(0, "hevc", Some("Rext"), "4:2:2", 10).describe(), "HEVC Rext (4:2:2 10-bit)");
        assert_eq!(facts(0, "vp9", Some("Profile 2"), "4:2:0", 10).describe(), "VP9 Profile 2 (4:2:0 10-bit)");
        let bare = Facts { codec: "prores".into(), ..Facts::default() };
        assert_eq!(bare.describe(), "ProRes");
        assert_eq!(codec_name("weirdcodec"), "WEIRDCODEC");
    }

    #[test]
    fn gpu_or_pending_has_no_reason() {
        assert_eq!(facts(ffi::HW_PENDING, "h264", None, "4:2:0", 8).cpu_reason("no NVIDIA GPU"), None);
        assert_eq!(facts(ffi::HW_TRYING, "h264", None, "4:2:0", 8).cpu_reason("no NVIDIA GPU"), None);
    }

    #[test]
    fn reasons_before_decoding() {
        let f = facts(ffi::HW_OFF, "h264", None, "4:2:0", 8);
        assert_eq!(f.cpu_reason("no NVIDIA GPU").unwrap(), "no NVIDIA GPU");
        let f = facts(ffi::HW_NO_CONFIG, "prores", Some("HQ"), "4:2:2", 10);
        assert_eq!(f.cpu_reason("").unwrap(), "FFmpeg has no GPU decoder for ProRes");
        let f = Facts {
            device_error: Some("Operation not permitted".into()),
            ..facts(ffi::HW_DEVICE_FAILED, "h264", None, "4:2:0", 8)
        };
        assert_eq!(f.cpu_reason("").unwrap(), "the GPU decoder failed to start: Operation not permitted");
        let f = with(f, &["Cannot load libcuda.so.1"]);
        assert_eq!(f.cpu_reason("").unwrap(), "the GPU decoder failed to start: Cannot load libcuda.so.1");
    }

    #[test]
    fn reasons_from_ffmpegs_messages() {
        let h444 = facts(ffi::HW_INIT_FAILED, "h264", Some("High 4:4:4 Predictive"), "4:4:4", 8);
        let f = with(
            h444.clone(),
            &[
                "Hardware is lacking required capabilities",
                "Failed setup for format cuda: hwaccel initialisation returned error.",
            ],
        );
        assert_eq!(f.cpu_reason("").unwrap(), "this GPU's video decoder can't do H.264 High 4:4:4 Predictive");

        let f = with(h444.clone(), &["Unsupported chroma format"]);
        assert_eq!(f.cpu_reason("").unwrap(), "FFmpeg's GPU decoder doesn't support H.264 High 4:4:4 Predictive");

        let big = facts(ffi::HW_INIT_FAILED, "h264", Some("High"), "4:2:0", 8);
        let f = with(big, &["Video width 8192 not within range from 48 to 4096"]);
        assert_eq!(
            f.cpu_reason("").unwrap(),
            "this GPU's video decoder can't do H.264 High (4:2:0 8-bit) at 1920x1080 \
             (Video width 8192 not within range from 48 to 4096)"
        );

        let f = with(h444.clone(), &["Cannot load nvcuvid.dll"]);
        assert!(f.cpu_reason("").unwrap().contains("(nvcuvid) couldn't be loaded"));

        let f = with(h444.clone(), &["cuvidCreateDecoder(...) failed -> CUDA_ERROR_OUT_OF_MEMORY: out of memory"]);
        assert_eq!(f.cpu_reason("").unwrap(), "the GPU decoder failed to start: out of GPU memory");

        let f = with(
            h444.clone(),
            &[
                "cuvidCreateDecoder failed -> CUDA_ERROR_INVALID_VALUE",
                "Failed setup for format cuda: hwaccel initialisation returned error.",
            ],
        );
        assert_eq!(
            f.cpu_reason("").unwrap(),
            "the GPU decoder failed to start: cuvidCreateDecoder failed -> CUDA_ERROR_INVALID_VALUE"
        );

        let f = with(h444.clone(), &["Failed setup for format cuda: hwaccel initialisation returned error."]);
        assert_eq!(
            f.cpu_reason("").unwrap(),
            "the GPU decoder failed to start: Failed setup for format cuda: hwaccel initialisation returned error"
        );
        assert_eq!(h444.cpu_reason("").unwrap(), "the GPU decoder failed to start (FFmpeg didn't say why)");
    }

    #[test]
    fn reason_when_ffmpeg_offers_no_gpu_format() {
        let f = facts(ffi::HW_NOT_OFFERED, "h264", Some("High 4:2:2"), "4:2:2", 10);
        assert_eq!(f.cpu_reason("").unwrap(), "FFmpeg can't decode H.264 High 4:2:2 on the GPU");
    }
}
