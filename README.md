# Sharpsight

A video player for Windows and Linux that makes video look better as it plays, using
NVIDIA RTX Video Super Resolution and small networks of its own, and shows you exactly
what it's doing.

NVIDIA RTX GPUs only. Any RTX card plays with VSR, and Auto picks the most it can keep up
with. The full settings on 4K60 video (VSR's top levels with frame generation) need an
RTX 4080 or 5070 Ti, or faster; lower frame rates and sizes ask much less.

## What's different

Most desktop players treat AI upscaling as a driver switch you turn on and hope for the
best. Sharpsight is built around it.

- **Better video even when it isn't upscaled.** VSR isn't only for small video on a big
  screen. Video shown at its own size, such as 4K on a 4K screen or 1080p in a 1080p
  window, still goes through VSR at native resolution, which cleans up compression
  artefacts without changing the size. A same-size denoise or deblur pass can go on top.
  Where VSR only switches on when a picture is being scaled up, a 4K file on a 4K screen
  gets nothing; here it gets the full treatment.
- **Upscaling you can steer.** The quality level, strength, a denoise or deblur pass
  before upscaling, and TrueHDR are sliders, not a buried on/off toggle. Profiles keep
  whole sets of settings: switch between them from a drop-down, and each video remembers
  the profile it was played with (a new one gets the last one used). A before/after wipe,
  and a key you hold to see the original, show what each setting changes.
- **Deinterlacing by a neural network of its own.** Interlaced video (TV recordings,
  DVDs, camcorder footage) is deinterlaced on the GPU, automatically, by a small network
  trained for the job. Where the picture moves, it rebuilds each missing line from the
  field itself and from the fields either side, lined up along the motion. So hair, hands
  and moving edges stay clean instead of breaking into staircases, and fences, blinds and
  stripes don't break up. Still areas keep their full detail. It comes before VSR, so the
  upscaler starts from a clean picture. On test clips scored against their progressive
  originals, it beats FFmpeg's bwdif by 0.8 to 7 dB, the most on moving diagonal stripes.
  Film sent as interlaced video is put back together frame by frame (inverse telecine).
- **Skin texture (beta).** Phone cameras' noise reduction smooths skin until faces look
  waxy, and VSR can't put back what was never encoded. An optional slider runs a second
  small network of Sharpsight's own on the video before upscaling. It adds a fine, even
  texture to skin, guided by skin-tone colour so the rest of the picture is left alone.
  The texture is made up, not recovered (it won't invent pores), but it comes from the
  picture itself, so it moves with the face instead of crawling like added grain. On test
  clips degraded the way phones do, it brings skin's fine detail from 43% of the
  original's to 77%, with no loss in PSNR. It costs under 1 ms a frame at 1080p on an
  RTX 5070 Ti. It's off by default, and marked beta while it's tuned: other warm colours
  such as wood and sand get a little of the texture too.
- **Motion deblur (beta).** A slow shutter (a phone's in low light, mostly) smears
  anything that moves. RTX Video's own deblur only sharpens: on test clips it doubles
  the detail's strength but takes the picture *further* from the sharp original, and
  spoils still areas. Sharpsight's network looks at each frame and the two before it,
  and puts back real detail, closer to the original by every measure, with still areas
  left alone. It brings back only some of it, so long smears stay soft. It runs before
  upscaling and costs under 2 ms a frame at 1080p on an RTX 5070 Ti. It's off by
  default.
- **Denoising (beta).** For the noise a phone's small sensor makes in low light. Like
  the deblur, a network looks at each frame and the two before it, so it can tell noise
  (which changes from frame to frame) from detail (which doesn't). On test clips it
  brings noisy video 4.3 dB closer to the clean original, twice what RTX Video's own
  Denoise manages, and keeps more of the real detail. It's for sensor noise, not film
  grain, which it softens too. About 2 ms a frame at 1080p on an RTX 5070 Ti (the same
  network shape as the deblur); off by default.
- **An upscaler of its own (beta).** Besides RTX Video's families, "Sharpsight (beta)"
  is a 2× upscaler trained here, which looks at each frame and the two before it. On
  test clips scored against their originals, its Ultra level is level with RTX Video's
  best setting on clean video and just behind it on streamed, and its detail varies less
  from frame to frame. A checkbox blends it half and half into RTX Video's picture: the
  two go wrong in different places, so the mix beats either alone and is steadier. That
  costs a few milliseconds more. Both work on HDR video too, and 1080p to 4K fits a 60 fps
  frame easily (about 3 ms Normal, 5 ms Ultra on an RTX 5070 Ti). The blend is off by default.
- **Steady shaky video (beta).** For handheld and phone video: the camera's shake is
  measured each frame and the picture held still against it, while pans are kept. It
  crops 2% to 8% off each side to make room, and takes out about three quarters of the
  shake on a test clip. Shifts only, not turns, and off by default.
- **Auto: the best your GPU can keep up with.** Sharpsight measures every frame on the GPU
  and picks the highest quality (and frame generation) that fits the frame budget. It
  steps down before frames drop, and steps up again when there's room. There's no need to
  guess whether High or Ultra will stutter on a 4K60 file.
- **Readouts timed on the GPU.** Frame time is broken down per stage (decode, convert,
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
  displays, with the audio clock still in charge, so lip sync holds.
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
  mapped on an SDR one. TrueHDR can turn SDR video into HDR for an HDR display. In full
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

See `scripts/` for fetching FFmpeg and libass on Windows. `scripts/package.ps1` builds
the zip and the installer. `scripts/package-msix.ps1` builds the Microsoft Store package
(with the `store` feature: the Store does the updates and the file associations); what's
entered in Partner Center is in `packaging/msix/store-listing.md`. The privacy policy is
`PRIVACY.md`.

## Licence

MIT or Apache-2.0, at your option. The third-party components shipped with it are listed
in `THIRD-PARTY.txt` in the package.

Sharpsight's own networks (the deinterlacer, skin texture, motion deblur and upscaler)
were trained on frames from the Blender Foundation's open movies *Sintel*, *Tears of
Steel* and *Big Buck Bunny* (CC BY 3.0, © Blender Foundation, www.blender.org), plus
generated patterns. The training scripts are in `scripts/deint-train/`,
`scripts/texture-train/`, `scripts/blur-train/` and `scripts/upscale-train/`.

What we've tried and measured on the picture is written up in
[docs/research.md](docs/research.md). That covers the networks above, and how RTX Video's
deblur and upscaling compare with the originals. What we'd try next is in
[docs/roadmap.md](docs/roadmap.md).
