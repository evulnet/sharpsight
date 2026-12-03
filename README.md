# Sharpsight

A video player for Windows and Linux that makes video look better as it plays, using
NVIDIA RTX Video Super Resolution, and shows you exactly what it's doing.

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
  libass. Deinterlacing, inverse telecine and black-bar detection happen automatically,
  and phone video stored on its side plays upright.
- **Respectful by default.** The installer is per-user and needs no admin. Sharpsight is
  offered under "Open with" for video files, but it never takes over your defaults; you
  choose it in Settings if you want it. The once-a-day update check (which you can turn
  off) sends nothing but the request itself.
- **Written in Rust**, and dual-licensed MIT or Apache-2.0.

## Building

See `scripts/` for fetching FFmpeg and libass on Windows. `scripts/package.ps1` builds
the zip and the installer.

## Licence

MIT or Apache-2.0, at your option. The third-party components shipped with it are listed
in `THIRD-PARTY.txt` in the package.
