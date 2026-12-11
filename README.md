# Sharpsight

A video player with neural networks of its own. They upscale, deinterlace, deblur,
denoise and put texture back on skin. Each was trained here on open films and runs in
real time on the GPU, inside the player. Sharpsight shows you exactly what each stage is
doing and what it costs.

The networks aren't tied to one maker's hardware: they're small convolutional networks
whose weights are plain files, and each GPU gets its own kernels for them.

- **Windows and Linux, NVIDIA RTX GPUs** (released): the networks run on the tensor
  cores every RTX card has, and NVIDIA's RTX Video is built in as well, as a second
  upscaler.
- **macOS on Apple silicon** (beta): the same networks on Metal. See [Macs](#macs)
  below.

On an RTX 5070 Ti, from
1080p to 4K, Sharpsight's upscaler takes about 2.5 ms a frame at Normal and 4.5 ms at
Ultra on an RTX 5070 Ti. A 4K 60 fps video with denoise, deblur, skin texture and
steadying all on takes about 10 ms of its 16.7 ms frame. RTX Video's top levels with
frame generation on 4K60 video need an RTX 4080 or 5070 Ti, or faster. Auto picks the
most your card can keep up with.

## A player with its own networks

Most desktop players hand the picture to the driver's upscaler and hope for the best.
Sharpsight does the work itself. Its networks are small convolutional networks, written
straight to the tensor cores (half-float products and sums, which GeForce cards run at
twice the rate). Each is trained for one job on the Blender Foundation's open films and
scored against the originals. Most of them look at each frame and the two before it, so
they can tell detail, which stays, from noise and shimmer, which don't.

- **An upscaler of its own, on by default.** It makes the video twice its size, and the
  display scales the rest. On test clips scored against their originals, its Ultra level
  is level with RTX Video's best setting on clean video and just behind it on streamed.
  Its detail varies less from frame to frame, so fine texture doesn't shimmer, and its
  detail goes on colour edges too, so coloured text and outlines come out sharp. It works
  on HDR video too, and costs about what RTX Video does. Video shown at its own size (4K
  on a 4K screen) is left as it is, unless you turn on Supersample.
- **Deinterlacing by a neural network of its own.** Interlaced video (TV recordings,
  DVDs, camcorder footage) is deinterlaced on the GPU, automatically, by a small network
  trained for the job. Where the picture moves, it rebuilds each missing line from the
  field itself and from the fields either side, lined up along the motion. So hair, hands
  and moving edges stay clean instead of breaking into staircases, and fences, blinds and
  stripes don't break up. Still areas keep their full detail. It comes before upscaling,
  so the upscaler starts from a clean picture. On test clips scored against their
  progressive originals, it beats FFmpeg's bwdif by 0.8 to 7 dB, the most on moving
  diagonal stripes. Film sent as interlaced video is put back together frame by frame
  (inverse telecine).
- **Motion deblur.** A slow shutter (a phone's in low light, mostly) smears anything that
  moves. RTX Video's own deblur only sharpens: on test clips it doubles the detail's
  strength but takes the picture *further* from the sharp original, and spoils still
  areas. Sharpsight's network puts back real detail, closer to the original by every
  measure, with still areas left alone. It brings back only some of it, so long smears
  stay soft. It costs about 1 ms a frame at 1080p on an RTX 5070 Ti. It's off by default.
- **Denoising.** For the noise a phone's small sensor makes in low light. Because
  noise changes from frame to frame and detail doesn't, the network can tell the two
  apart. On test clips it brings noisy video 4.3 dB closer to the clean original, twice
  what RTX Video's own Denoise manages, and keeps more of the real detail. It's for
  sensor noise, not film grain, which it softens too. About 1 ms a frame at 1080p on an
  RTX 5070 Ti; off by default.
- **Skin texture.** Phone cameras' noise reduction smooths skin until faces look
  waxy, and no upscaler can put back what was never encoded. This network adds a fine,
  even texture to skin, guided by skin-tone colour so the rest of the picture is left
  alone. The texture is made up, not recovered (it won't invent pores), but it comes from
  the picture itself, so it moves with the face instead of crawling like added grain. On
  test clips degraded the way phones do, it brings skin's fine detail from 43% of the
  original's to 77%, with no loss in PSNR. Under 1 ms a frame at 1080p on an RTX 5070 Ti.
  It's off by default. Other warm colours such as wood and sand get a little of the
  texture too.
- **Steady shaky video.** For handheld and phone video: the camera's shake is
  measured each frame and the picture held still against it, while pans are kept. It
  crops 2% to 8% off each side to make room, and takes out about three quarters of the
  shake on a test clip. Shifts only, not turns, and off by default.

## RTX Video, as a backstop

NVIDIA's RTX Video Super Resolution is one click away, for what Sharpsight's own upscaler
doesn't do, or to compare against.

- **Tuned to the source.** VSR's source types (Standard, High bitrate, Streaming) are
  picked for each video from how much data it has for its size and codec. The thresholds
  come from a ladder of bitrates measured in three codecs, not guesswork. VSR scales to
  any size, not just twice.
- **Better video even when it isn't upscaled.** Video shown at its own size, such as 4K
  on a 4K screen, can still go through VSR at native resolution. That cleans up
  compression artefacts without changing the size, and a same-size denoise or deblur
  pass can go on top.
- **Both at once.** A checkbox blends Sharpsight's upscaler half and half into VSR's
  picture. The two go wrong in different places, so the mix scored better than either
  alone, and it's steadier. It costs a couple of milliseconds more.
- **TrueHDR and frame generation** come from NVIDIA too: SDR made HDR for an HDR display,
  and in-between frames for high-refresh screens. Sharpsight has its own of both as a
  choice, with no SDK to install: SDR to HDR by a formula that keeps the SDR grade's
  colours, and frame generation from the optical flow hardware in RTX cards (RTX 20 and
  newer, 10-bit HDR video too).

## Macs

A beta for Apple silicon (M1 and newer), on macOS 13 or newer: download
`Sharpsight-<version>-macos-arm64.zip` from the
[releases](https://github.com/evulnet/sharpsight/releases), unzip it and move
Sharpsight to Applications. The app isn't signed with an Apple Developer ID yet, so the
first time it's opened macOS says it can't check it: choose Done, then in System Settings,
Privacy & Security, choose Open Anyway (or run
`xattr -dr com.apple.quarantine /Applications/Sharpsight.app` once). It's been tested on
an M4 Pro with macOS 27.

What it does:

- **Playback**, with the same player and settings as on Windows and Linux, decoding on
  the GPU with VideoToolbox: 4K HDR plays at full speed on an M4 Pro, with the HDR
  measure (HDR's tone mapped to SDR), thumbnails and styled subtitles.
- **Sharpsight's upscaler on Metal**, from the same trained weights. On an M4 Pro it
  keeps up at Normal and Ultra up to 720p video, and at Normal for 24 fps 1080p (Winograd
  convolutions made the layers about 1.5 times faster). If a Mac can't keep up, the
  player turns the upscaler off and says why.
- **Denoise, motion deblur, skin texture, Steady shaky video, the colour-edge pass and
  deinterlacing** on Metal (the GPU keeps up with 1080i to 59.94p).
- **Frame generation** from Sharpsight's own optical flow, worked out on the GPU: 24 fps
  video at 60 Hz shows 60 pictures a second.

Not yet: exporting (it uses NVIDIA's encoder), opening videos from Finder (drop them on
the window, or use Open), HDR shown as HDR, and AV1 on chips without an AV1 decoder (M1
and M2). Interlaced H.264 is decoded on the CPU (VideoToolbox doesn't take it).

What's planned: a signed app; the networks on the
matrix units in M5's GPU cores (Metal 4's tensor API), which should let Ultra and 4K keep
up. RTX Video, TrueHDR and NVIDIA's frame generation are NVIDIA's and stay Windows and
Linux only. The plan is in [docs/roadmap.md](docs/roadmap.md#macs), and what was
measured on the way is in [docs/research.md](docs/research.md).

## Everything else

- **Settings you can steer.** The level and strength of each stage are sliders, not a
  buried on/off toggle. Profiles keep whole sets of settings: switch between them from a
  drop-down, and each video remembers the profile it was played with (a new one gets the
  last one used). A before/after wipe, and a key you hold to see the original, show what
  each setting changes.
- **4K in a window costs what the window does.** Video shown well below its size (4K in
  a window, or on a 1080p screen) is shrunk on the GPU straight after decoding, to about
  the size shown, so the networks, RTX Video and the conversion work on the pixels you
  see, not up to sixteen times as many. It's shrunk in steps (a quarter, three eighths,
  half, three quarters), so dragging a window doesn't restart anything. The shrink, and
  the display's own, are done in linear light: thin bright lines, stars and coloured
  detail keep their brightness rather than going dim, as they do when a picture is
  averaged as it's stored.
- **Auto: the best your GPU can keep up with.** Sharpsight measures every frame on the GPU
  and picks the highest quality (and frame generation) that fits the frame budget. It
  steps down before frames drop, and steps up again when there's room. There's no need to
  guess whether High or Ultra will stutter on a 4K60 file.
- **Readouts timed on the GPU.** Frame time is broken down per stage (decode, each network, convert,
  restore, upscale, display), with means and 95th percentiles. You also see the share of
  the frame budget used, and dropped and late frames. These figures come from CUDA events,
  not the CPU's clock.
- **The decode path is always visible.** A badge says whether the GPU (NVDEC) is decoding
  or the CPU is. If it's the CPU, the badge gives the exact reason, which comes from asking
  the GPU itself rather than from a hard-coded list.
- **Export what you see.** The enhanced video, with its sharpening, film grain and crop,
  can be saved to a file, encoded on the GPU with NVENC: H.264, HEVC or AV1, at a
  quality or a bitrate, with the preset, 8 or 10 bits, and the size (up to 4K) yours to
  pick. Frame generation can raise the frame rate on the way (24 fps to 60, say), HDR
  stays HDR10, and the sound, subtitles, fonts and chapters are copied as they are. Mark
  a part on the seek bar to export just that, or queue up the whole playlist; each
  export shows its progress, speed in fps, time left and size, and can be cancelled. It
  works from the command line too (`sharpsight export FILE`).
- **Frame generation for smooth motion.** It adds in-between frames to fill high-refresh
  displays, with the audio clock still in charge, so lip sync holds. NVIDIA's or
  Sharpsight's: ours finds the motion once a pair of frames and costs about 0.1 ms per
  in-between frame at 1080p.
- **Frame pacing built for G-Sync and FreeSync.** With variable refresh on, each frame is
  presented when it's due instead of at the next fixed refresh. In testing, at 30 fps on a
  144 Hz display, the average lateness fell from about 3 ms to 0.4 ms, and the 95th
  percentile from 5.7 ms to 0.6 ms.
- **Speed without chipmunks.** Playback runs from 0.25x to 4x with the pitch kept, and the
  speed changes smoothly. Night mode evens out loud and quiet scenes.
- **Bitstreaming without set-up.** Dolby TrueHD and DTS-HD, with Atmos and DTS:X, can go
  to a receiver undecoded. Track by track, Sharpsight finds out what the device takes and
  decodes the rest itself, so a track never plays silent because of a format the device
  wouldn't take.
- **Sound that survives unplugging.** When the output device goes away or the default
  changes, playback carries on and the sound comes back on the new device.
- **No set-up.** There are no codec packs, filter chains or renderer menus. FFmpeg (LGPL)
  ships inside, and subtitles (including styled ASS with embedded fonts) render with
  libass. Deinterlacing and black-bar detection happen automatically, and phone video
  stored on its side plays upright.
- **HDR handled properly.** HDR10 video goes out as HDR on an HDR display, and is tone
  mapped on an SDR one. SDR video can be made HDR for an HDR display, by NVIDIA's
  TrueHDR or by Sharpsight's own (a formula, on any GPU, no SDK: middle tones kept as SDR
  shows them, highlights bent up towards the peak). In full
  screen the display can switch to a refresh rate that fits the video (23.976 fps at
  23.976, 47.952 or 119.88 Hz), so pans don't judder.
- **Screenshots at full quality.** A screenshot is a PNG at the picture's own resolution:
  the enhanced picture, the original, or the two side by side. HDR is saved as 16-bit PQ.
  You choose the folder.
- **The everyday things, done well.** A playlist (videos, folders and M3U files, dragged
  into order, played through or repeated), thumbnails over the seek bar, chapter marks,
  picking up where you left off, zoom and pan, picture shapes, a crop of your own, and
  black bars cut off automatically. Subtitles can be restyled, moved, retimed and shown
  two at once, and your languages pick the sound and subtitle tracks. Every key can be
  changed, and there's a preset for the keys other Windows players use.
- **Respectful by default.** The installer is per-user and needs no admin. Sharpsight is
  offered under "Open with" for video files, but it never takes over your defaults; you
  choose it in Settings if you want it. The once-a-day update check (which you can turn
  off) sends nothing but the request itself.
- **Easy to report problems with.** Each run writes a diagnostic log with file names and
  paths masked, replaced at the next start, and About copies the versions, GPU and
  system for a bug report.
- **Written in Rust**, and dual-licensed MIT or Apache-2.0.

## Building

On a Mac: `cargo build --release -p sharpsight`, with FFmpeg from Homebrew (the Metal
shaders compile when the player starts, so Xcode isn't needed). `scripts/package-mac.sh`
builds the app and its zip, with FFmpeg (LGPL) and libass built from source by
`scripts/build-mac-deps.sh`. On Windows, see `scripts/` for fetching FFmpeg and libass on Windows. `scripts/package.ps1` builds
the zip and the installer. `scripts/package-msix.ps1` builds the Microsoft Store package
(with the `store` feature: the Store does the updates and the file associations); what's
entered in Partner Center is in `packaging/msix/store-listing.md`. The privacy policy is
`PRIVACY.md`.

## Licence

MIT or Apache-2.0, at your option. The third-party components shipped with it are listed
in `THIRD-PARTY.txt` in the package.

Sharpsight's own networks (the upscaler, deinterlacer, motion deblur, denoiser and skin
texture) were trained on frames from the Blender Foundation's open movies *Sintel*, *Tears of
Steel* and *Big Buck Bunny* (CC BY 3.0, © Blender Foundation, www.blender.org), plus
generated patterns. The training scripts are in `scripts/deint-train/`,
`scripts/texture-train/`, `scripts/blur-train/`, `scripts/denoise-train/` and
`scripts/upscale-train/`.

What we've tried and measured on the picture is written up in
[docs/research.md](docs/research.md). That covers the networks above, and how RTX Video's
deblur and upscaling compare with the originals. What we'd try next is in
[docs/roadmap.md](docs/roadmap.md).
