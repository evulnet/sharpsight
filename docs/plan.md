# Sharpsight plan

What it takes for Sharpsight to be the video player used day to day, in the order the work
depends on itself. Each phase ends with something that plays.

## 1. The player, VSR sliders and live readouts (now)

- An eframe/wgpu window, with the video in a wgpu texture: host copies to start with,
  then (on Windows) VSR writing straight into wgpu's buffers through the D3D12 shared ring.
- The slider panel:
  - mode family and level;
  - strength;
  - output size (fit to window, fixed scale or native);
  - a stacked restore pass (denoise or deblur) before upscaling;
  - TrueHDR's controls;
  - presets.
- Before/after: a draggable split wipe, and a key you hold to see the original.
- Readouts, timed on the GPU with CUDA events, not by the CPU's clock:
  - fps achieved against the video's;
  - frame time per stage (decode, convert, restore, VSR, display), mean and 95th
    percentile over the last second;
  - VSR's share of the frame interval ("4.5 of 16.7 ms, 27 %");
  - dropped and late frames.
- **The decode path, always visible.** A badge in the panel shows either *GPU (NVDEC)* or
  *CPU fallback*, with the reason ("AV1 4:4:4 isn't supported by this GPU's decoder"). It
  also shows on screen for a few seconds when a file opens. Any copy through system memory
  is named in the readout too.

## 2. FFmpeg in-process

The work underneath items 1–3. Instead of piping from ffmpeg's command-line tool, Sharpsight
links FFmpeg's libraries (LGPL, loaded dynamically; an LGPL build ships with it on Windows,
and Linux uses the system's).

- libavformat demuxes every container, and hands NVDEC packets directly, with their times.
  That makes AV1 and VP9 possible: they can't go through the MPEG-TS trick used now.
- Every stream is visible, with its language and title tags, as are chapters and
  attachments (MKV fonts, which libass needs).
- Seeking is accurate to the frame.
- Audio is decoded in-process too, so switching tracks is instant.
- libavcodec decodes on the CPU, as the visible fallback, whatever NVDEC can't.

## 3. NVDEC for everything the GPU can decode

- **Codecs and formats:**
  - HEVC Main10 and Main12;
  - AV1 8- and 10-bit;
  - VP9 8-, 10- and 12-bit;
  - H.264, including 10-bit;
  - MPEG-2 and VC-1, for DVDs and older files;
  - 4:2:2 where the GPU has it (RTX 50 does, for H.264 and HEVC).
- **Asking the GPU:** `cuvidGetDecoderCaps` is queried at run time, so the GPU decides what
  it can do, with no hard-coded list. When the GPU can't decode a file, the reason given is
  exact.
- **10-bit output:** P010/P016 surfaces keep 10 and 12 bits as far as VSR's input. VSR takes
  RGB10A2, so 10-bit SDR isn't cut to 8 bits before upscaling.

## 4. Audio and subtitle tracks, and chapters

- Menus and shortcuts for audio, subtitle and video tracks, labelled from their tags.
- Preferred languages, such as audio "jpn, eng" and subtitles "eng, forced only".
  Remembered across files, and per series folder.
- Chapters on the seek bar, with next and previous keys.

## 5. Subtitles

- **Formats:**
  - SRT, WebVTT;
  - ASS/SSA through libass (ISC licence), using the fonts the MKV carries;
  - PGS (Blu-ray) and VobSub (DVD) bitmaps through libavcodec.
- **Sources:** tracks in the file, and external files next to it, found automatically. Text
  encodings are detected (chardetng), not assumed.
- **Drawn after VSR,** at the display's resolution. Text stays sharp, and the upscaler never
  smears subtitles.
- **Controls:** delay, size, position, and placing them in the black bars. A second
  subtitle can show at the same time (for language learning).

## 6. Colour

The groundwork for HDR.

- Each stream's matrix (BT.601, 709 or 2020), range, primaries, transfer and chroma siting
  are read and honoured. Gamut is converted (2020 to 709) where the display needs it.
- YUV-to-RGB is done by our own conversion, so every case is covered rather than only those
  NvCVImage knows.
- A 10-bit swapchain where the display takes one. Otherwise, the output is dithered to 8
  bits, not banded.
- **Found:** VSR (and its restore modes) takes RGBA8 or BGRA8, or with
  `ImageEncodingMode` 1, packed 10-bit RGB10A2 (`NVCV_RGB10A2` = 13, `NVCV_P32` = 11, codes
  not in the headers we have; found by `sharpsight vsr-probe`). So with VSR on, deep video
  goes through it in 10 bits (dithered from deeper ones). With VSR off (or when it has
  nothing to do), the picture stays in half floats all the way to the display, which
  dithers it to the window's 8 or 10 bits.
- **Done:** the conversion kernel decodes the transfer function, converts the gamut in
  linear light, tone maps HDR (BT.2390's EETF on maxRGB in PQ, from MaxCLL or the
  mastering peak down to SDR white, 203 nits) and encodes for the display. The panel shows
  the colours read, what they're shown as, and the precision carried.

## 7. HDR

- **Windows passthrough:** HDR10 goes to an HDR display with its metadata (an
  HDR10/scRGB swapchain).
- **Tone mapping to SDR:** BT.2390 with the peak measured per scene, adjustable in the
  panel.
- **Linux:** tone mapping to begin with. HDR output follows once the Wayland
  colour-management protocol is widely supported.
- **SDR to HDR:** RTX HDR (TrueHDR) takes RGBA8 and gives RGB10A2 HDR10 (PQ, BT.2020)
  only. **Done:** it runs after VSR (as NVIDIA's driver orders them) on SDR video when the
  display's in HDR, with its peak, middle grey, contrast, saturation and debanding in the
  panel's HDR section, its time in the performance table, and before/after against the
  SDR original. Presets hold VSR's settings only, so choosing one keeps RTX HDR's.
- **Done:** on a display with Windows' HDR on, HDR video goes out as scRGB half floats, or
  through VSR as 10-bit PQ, tone mapped to the display's peak when it's brighter; the
  window switches to an extended-sRGB-linear swapchain for it, with the controls and
  subtitles composited at SDR white. Each scene's brightness is measured on the GPU
  (block maxima, smoothed: fast up, slow down, at once on a cut) and tone mapped for.
  The panel's HDR section shows what the display reports and has the controls.

## 8. Deinterlacing

The usual built-in options (bob and blend) fall short. Good results tend to take add-on
filters and renderers, and film-sourced DVDs still often come out combed or juddery.

- **Cadence detection and inverse telecine.** 3:2 and 2:2 pulldown are found from
  repeat-field flags and how combed the fields are. Film then plays as the original
  progressive frames (23.976p), with nothing interpolated. Mixed material, such as anime
  with 60i overlays or edited TV, switches mode section by section.
- **Real interlaced video** plays at the field rate (50 or 60p). It uses NVDEC's
  motion-adaptive deinterlacer, which costs nothing. A higher-quality edge-directed pass
  (in the bwdif/NNEDI style) is optional.
- **Combing detection** on frames flagged progressive catches badly authored files.
- **Order:** deinterlace, then restore, then VSR, which clean progressive frames help
  most. The readout says what's happening: "1080i, 3:2 film cadence locked → 23.976p".
- **Done:** our own CUDA deinterlacer (sharpsight/src/deint.rs, kernels/deint.cu), on
  decoded frames from NVDEC or the CPU decoder alike. Each picture's fields are measured
  on the GPU (combing woven as it is and against the neighbours' other fields, and
  repeat fields by difference) and classed; a short window of classes picks the mode, with
  hysteresis so a still or a cut doesn't flip it:
  - **film** (3:2): fields matched back into frames, the repeat in each five dropped, and
    the four retimed evenly: 23.976p, nothing interpolated;
  - **video**: each field a frame (50 / 59.94p, or the frame rate if asked), bwdif-style
    motion adaptive, and by default **motion compensated**: each 16x16 block's motion is
    searched (to half a sample) into the fields either side, and the missing rows filled
    in from where the detail was, with bwdif's checks falling back where the motion's wrong;
  - **progressive inside** (PsF, 2:2): woven as it is.
  Pictures flagged progressive are watched for combing (Auto mode). The panel's
  "Interlaced video" section has the mode (Auto / Always / Off), film, field rate,
  combing detection and motion compensation, with what's being done in words; the
  performance table has its time ("Fields": about 1 ms a 1080i picture, 2.5 with motion
  compensation, on the test machine).
  - Scored (luma PSNR, dB) against the progressive source, on generated clips (a
    mandelbrot zoom beside colour bars, and a half-sample pan over a mandelbrot), against
    FFmpeg's deinterlacers:

    | Clip | Ours (MC) | bwdif | yadif | w3fdif | estdif | bob | blend | weave |
    |---|---|---|---|---|---|---|---|---|
    | Zoom | 32.14 | 31.72 | 32.02 | 31.46 | 31.22 | 31.18 | 30.54 | 29.58 |
    | Pan | 39.17 | 38.75 | 38.55 | 38.72 | 38.25 | 37.64 | 36.93 | 35.52 |

    Bob and blend are the usual built-in options. Without motion compensation ours equals
    bwdif. NVDEC's own deinterlacer isn't used: it doesn't see the cadence, and
    the CPU decoder's frames need doing too.
- **Next: moving edges.** Where there's motion (and motion compensation doesn't
  apply), a missing row is filled straight up and down from the four nearest rows in its
  column, as in bwdif. A slanted edge falls between those columns, so moving diagonals come
  out as staircases. That's the artifact left to fix, in this order, each scored against
  the progressive source (edges especially) before going on:
  1. **Edge-directed filling** (in the EEDI style, our own). For each missing sample in
     a moving area, try slopes from steep to shallow, comparing short runs of the rows
     above and below along each. Fill along the best one only when it's clearly better
     than vertical, keeping the result between the samples it came from and within the
     existing temporal clamp. Flat areas and texture come out as now.
     **Done.** Slopes out to 8 samples across (about 14 degrees), whole samples then half,
     checked against the rows beyond, eased in from vertical by how clear the match is, and
     kept between the samples straight above and below (or a thin line gets broken up).
     Motion compensated, a vector a fraction off put moving edges a little to one side
     row by row, which was most of the staircase; where there's a clear edge and the
     compensated sample is off it, the edge wins. Scored as above, plus a clip of
     anti-aliased stripes at 6, 14, 30 and 60 degrees moving 3 samples a frame:

     | Clip | Before (MC) | Now (MC) | Before (no MC) | Now (no MC) | bwdif | yadif | estdif |
     |---|---|---|---|---|---|---|---|
     | Stripes | 31.43 | 35.27 | 28.27 | 34.79 | 28.28 | 32.30 | 36.12 |
     | Zoom | 32.14 | 32.26 | 31.72 | 31.94 | 31.72 | 32.02 | 31.22 |
     | Pan | 39.17 | 39.06 | 38.76 | 38.84 | 38.75 | 38.55 | 38.25 |

     It costs about 0.5 to 2 ms more a 1080i picture (the most where everything moves).
     SHARPSIGHT_NO_EDGES=1 turns it off, for comparing.
  2. **A small trained interpolator** (in the NNEDI style, with our own weights). A tiny
     per-sample network, run in CUDA, that predicts missing rows. It's trained on
     progressive video with rows removed, so it handles very shallow angles and fine
     detail better than a rule does. Only if 1 leaves visible staircases.
     **Done** (1 still left staircases on fast hands and hair). A gated mixture of 16
     linear experts (a 32-wide hidden layer picks the blend) over the 6 field rows and 17
     columns around the sample, normalised by the window's mean and spread; about 4,400
     weights, in `__constant__` memory, generated into kernels/deint_nn.h. Trained
     (scripts/deint-train/) on frames of the Blender open movies, made interlaced, mining
     the samples a vertical fill gets most wrong.
  3. **Using the fields either side, along the motion.** Rather than smoothing afterwards,
     a second network fills moving lines from the field and from the fields one and two
     either side, each moved along the block's motion (182 inputs, weights in
     kernels/deint_nnt.h). It takes over from both the spatial network and the motion
     compensation where there are vectors, and learns where the motion can be trusted.
     Wrong vectors on repeating patterns first left dashes on stripes; the fields two
     away and generated moving gratings in training fixed that. **Done**, and the default
     (SHARPSIGHT_LEARNED: 0 the edge search, 1 the spatial network, 2 that plus motion
     compensation, 3 the temporal network). One thread now does a pair of rows, which
     keeps warps busy. Scored (MC on):

     | Clip | Edges | Spatial net | Temporal net | bwdif |
     |---|---|---|---|---|
     | Stripes | 35.27 | 35.41 | 35.23 | 28.28 |
     | Zoom | 32.26 | 32.49 | 32.54 | 31.72 |
     | Pan | 39.06 | 39.38 | 39.89 | 38.75 |

     On held-out film frames: vertical 32.44, spatial 34.21, temporal 36.87; on held-out
     gratings, spatial 30.93, temporal 34.57. A 1080i field costs about 6.6 ms (spatial
     4.5, edges 3.1, none 2.3). By eye it's the fix: moving hands and hair stay clean.

  The well-known filters these follow (EEDI2/3, NNEDI3, QTGMC) are GPL, as are NNEDI3's
  weights, so none of their code or data is used: only the published ideas.

## 9. Playback controls

- **Frame stepping, forwards and back.** Stepping back is instant from a cache of recently
  decoded frames on the GPU, and decodes from the last keyframe beyond that.
- **Speed** from 0.25× to 4×, with the audio's pitch kept (time-stretched, not resampled).
- **Resume:** each file's position is remembered. Recent files.
- **Screenshots** of the original frame, the enhanced frame, or a side-by-side of both,
  at their own resolution.
- **Picture:** aspect ratio override, crop (with automatic black-bar detection), and zoom
  and pan.
- **Done:** stepping back seeks to a little before the frame on screen and shows the last
  frame made before it, so it works the same for field-rate video and for film, whose
  frame times depend on where the cadence was picked up. The frames decoded on the way
  are kept on the GPU (up to 120, or 512 MB), so further steps back, and forward again
  through them, are instant. The first step back on a 1080p60 file with a keyframe only
  every 10 s takes about 0.3 s. When MPEG-TS seeking lands after the time asked for, the
  seek is retried from further back, and from the very start by bytes. Speed (0.25× to
  4×, pitch kept), sound delay and night mode are in the panel and on keys. Positions are
  remembered for each file, with a Recent menu. Screenshots of the enhanced picture, the
  original, or both side by side are saved as PNG, 16-bit PQ BT.2020 (cICP-tagged) for
  HDR. Black bars are measured twice a second, settled on after five agreeing
  measurements, and given up at once if the picture shows in them. The picture's shape
  can be overridden, and it can be zoomed and moved, with VSR upscaling to the size it's
  shown at.

## 10. Seek bar, on-screen display, shortcuts

- **Thumbnails when hovering the seek bar,** from a second low-resolution decoder
  session, cached.
- **An on-screen display** for volume, seeking, track changes and mode changes.
- **Customisable shortcuts,** with a preset that matches MPC-HC's defaults.
- **Done:** hovering over the seek bar shows a thumbnail. A second reader of the file and
  its own decoder (NVDEC when there's a GPU, on a thread of its own) decode the keyframe
  at or before the time, and it's made 320 pixels wide on the CPU, with HDR tone mapped
  on the largest component as the player does. Only the latest request is decoded, and
  up to 400 are kept. The on-screen display covers speed, delay, volume, shape, zoom,
  crop, screenshots, the mode the field stage is in, and "picked up at" on resuming.
  Every action can be put on any keys from the panel, starting from Sharpsight's set or
  MPC-HC's. Holding O shows the original, unenhanced, while it's held (phase 1's
  leftover).

## Later (not started until asked)

- Buffered enhancement (FlashVSR) and offline enhancement (SeedVR2).
- **Done:** frame generation, and bitstreaming (WASAPI exclusive mode).
- Matching the display's refresh rate.
- A web interface for remote control, and more command-line switches.
- Custom shaders, DVD and Blu-ray menus, network streams, translations.
