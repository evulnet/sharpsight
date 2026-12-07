# Sharpsight: Microsoft Store listing

What's entered in Partner Center for the Store version, kept here so it can be reused and
kept up to date. The package is made by `scripts/package-msix.ps1`.

## Identity

| | |
|---|---|
| Name | Sharpsight |
| Package/Identity/Name | `Palmatum.Sharpsight` |
| Package/Identity/Publisher | `CN=A5B09595-F75D-429E-82CD-5B6F79A0FA7D` |
| Publisher display name | Palmatum |
| Privacy policy | https://github.com/evulnet/sharpsight/blob/main/PRIVACY.md |

Partner Center requires the privacy policy URL because of the capability the package declares
(runFullTrust): under Properties, "uses personal information" has to stay **Yes**, with the URL,
or the section stays incomplete.

## Titles

| | |
|---|---|
| Short title | Sharpsight |
| Sort title | Sharpsight |
| Voice title | Sharpsight |

## Short description

A video player that makes video look better as it plays, with NVIDIA RTX Video Super
Resolution.

## Description

Sharpsight is a video player built around NVIDIA RTX Video Super Resolution. It cleans up
compression artefacts and upscales video on your graphics card as it plays, and shows you
exactly what it's doing.

VSR works even when video isn't being scaled up: a 4K file on a 4K screen still gets cleaned
up. The quality level, strength, denoise and deblur, and TrueHDR are sliders, not a buried
switch, with a before/after wipe to see each change. Auto picks the most your GPU can keep
up with, frame by frame. Frame generation fills high-refresh displays with smooth motion.

Interlaced video (TV recordings, DVDs, camcorder footage) is deinterlaced by a neural
network of Sharpsight's own, so moving edges stay clean, and film on DVD plays as its
original frames.

There's no set-up: subtitles, HDR, bitstreaming to a receiver, playlists, chapters and
screenshots all work out of the box. The enhanced video can be exported with NVENC.

Sharpsight needs an NVIDIA GeForce RTX graphics card. NVIDIA's VFX SDK, which provides
VSR, TrueHDR and frame generation, isn't included: Sharpsight downloads it from NVIDIA,
under NVIDIA's licence, the first time you set VSR up.

Sharpsight is free and open source (MIT or Apache-2.0): github.com/evulnet/sharpsight

Screenshots: Tears of Steel, Big Buck Bunny and Sintel (CC BY 3.0, © Blender Foundation,
www.blender.org).

## Features

- RTX Video Super Resolution on every video, even at its own size
- Sliders for VSR's level and strength, denoise, deblur and TrueHDR, with a before/after wipe
- Auto: the best quality your GPU can keep up with
- Frame generation for smooth motion on high-refresh displays
- Deinterlacing by a neural network of its own, and inverse telecine for film
- GPU timings for each stage, and a badge that says how the video's decoded
- Export the enhanced video with NVENC (H.264, HEVC, AV1)
- HDR10, subtitles with styled ASS, bitstreaming Dolby TrueHD and DTS-HD
- Free and open source

## Copyright and trademark info

© 2026 The Sharpsight contributors

## Additional license terms

Sharpsight is free and open source software, licensed under the MIT License or the Apache
License 2.0, at your option: https://github.com/evulnet/sharpsight. It includes FFmpeg
(LGPL 3) and libass (ISC); their licences are listed in THIRD-PARTY.txt in the app's
folder. NVIDIA's VFX SDK, which provides RTX Video Super Resolution, TrueHDR and frame
generation, is not part of Sharpsight: it is downloaded from NVIDIA when you set VSR up,
and is used under NVIDIA's own licence. NVIDIA, GeForce and RTX are trademarks of NVIDIA
Corporation.

## System requirements

| | Minimum | Recommended |
|---|---|---|
| Memory | 8 GB | 16 GB |
| DirectX | DirectX 12 API, Hardware Feature Level 12 | DirectX 12 API, Hardware Feature Level 12 |
| Video memory | 4 GB | 12 GB |
| Processor | 64-bit (x64) quad-core processor | 64-bit (x64) processor with 6 or more cores |
| Graphics | NVIDIA GeForce RTX 2060 or newer, with a current driver | NVIDIA GeForce RTX 4080 or RTX 5070 Ti or faster, for 4K60 at the top settings |

## Images

In `packaging/msix/store/`, ready to upload:

| File | Where |
|---|---|
| `screenshot-1.png` | Screenshots, Desktop: the before/after wipe (*Tears of Steel*) |
| `screenshot-2.png` | Screenshots, Desktop: 60p with the panel's readouts (*Big Buck Bunny*) |
| `screenshot-3.png` | Screenshots, Desktop: *Sintel* |
| `poster-720x1080.png`, `poster-1440x2160.png` | Store logos, 9:16 poster art |
| `store-logo-1080.png` | Store logos, 1:1 box art |
| `store-logo-300.png` | Store logos, 1:1 app tile icon |

The logos and poster art are made by `scripts/make-icon.py`.

The screenshots are `sharpsight screenshot` (offscreen, default settings) at 1920x1080,
of the Blender Foundation's open movies (CC BY 3.0, © Blender Foundation,
www.blender.org). Credit them in the description if Partner Center's caption allows it.

## Submission notes (for certification)

Sharpsight is a desktop video player that decodes with FFmpeg (bundled, LGPL) and NVIDIA's
NVDEC, and enhances video with CUDA and NVIDIA's VFX SDK, so it needs runFullTrust.

It needs an NVIDIA GeForce RTX GPU. On a PC without an NVIDIA GPU or driver it opens and
says so in its window ("Sharpsight needs an NVIDIA graphics card"), with a link to NVIDIA's
drivers, and plays nothing; it doesn't crash.

NVIDIA's VFX SDK is not redistributed: when the user chooses to set VSR up, Sharpsight
downloads NVIDIA's own package from pypi.nvidia.com and checks it against a pinned SHA-256.
These are NVIDIA's libraries for the VSR feature the listing describes; they don't change the app.
The Store build has no update check of its own.
