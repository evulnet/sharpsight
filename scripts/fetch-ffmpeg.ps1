# Downloads an LGPL build of FFmpeg's shared libraries for Windows (BtbN's FFmpeg-Builds),
# checks it against the sha256 pinned here, and unpacks it. sharpsight-media builds against
# its include\ and lib\ (set SHARPSIGHT_FFMPEG_DIR to the folder), and its bin\ DLLs must be
# on PATH, or next to the exe, at run time.
#
#   powershell -ExecutionPolicy Bypass -File scripts\fetch-ffmpeg.ps1 [-Dest C:\some\folder]
param([string]$Dest = (Join-Path $PSScriptRoot "..\deps\ffmpeg"))
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest is very slow drawing progress
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$name = "ffmpeg-n8.1.4-win64-lgpl-shared-8.1"
$url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-12-03-12-48/$name.zip"
# The release asset's digest, as GitHub's API gives it.
$sha256 = "9b5b520180e6b356a4b8d56ec350fb48d6bb648caaedc5a156dfdbba8a0b5f1f"

if (Test-Path (Join-Path $Dest "bin\avcodec-*.dll")) {
    "FFmpeg is already in $Dest"
    exit 0
}
$parent = Split-Path -Parent $Dest
if ($parent -and -not (Test-Path $parent)) { New-Item -ItemType Directory $parent | Out-Null }
$zip = Join-Path $parent "$name.zip"
if (-not (Test-Path $zip)) {
    "downloading $url"
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile "$zip.part"
    Move-Item "$zip.part" $zip
}
$actual = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLowerInvariant()
if ($actual -ne $sha256) {
    Remove-Item $zip
    throw "$name.zip has sha256 $actual, not $sha256 (deleted it)"
}

# Unpack beside the destination, then move the archive's one top folder into place.
$tmp = "$Dest.unpacking"
if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
Expand-Archive -Path $zip -DestinationPath $tmp
$top = Join-Path $tmp $name
if (-not (Test-Path $top)) { throw "$name.zip doesn't contain the folder $name" }
if (Test-Path $Dest) { Remove-Item -Recurse -Force $Dest }
Move-Item $top $Dest
Remove-Item -Recurse -Force $tmp
Remove-Item $zip
"FFmpeg is in $Dest (set SHARPSIGHT_FFMPEG_DIR=$Dest; put $Dest\bin on PATH to run)"
