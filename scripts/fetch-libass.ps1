# Downloads libass for Windows (x64) from ShiftMediaProject's MSVC build, checks it against
# the sha256 pinned here, and keeps just ass.dll and the licences of what's built into it.
# ass.dll is one self-contained DLL: FreeType, FriBidi, HarfBuzz, fontconfig, libiconv,
# libxml2, liblzma and zlib are linked into it, and it finds system fonts with DirectWrite.
# It needs only Windows and the Visual C++ 2015-2022 runtime (vcruntime140.dll and
# vcruntime140_1.dll), which Rust programs built with MSVC need too.
#
# sharpsight-subs loads it at run time from next to the exe, or from SHARPSIGHT_LIBASS_DIR.
#
#   powershell -ExecutionPolicy Bypass -File scripts\fetch-libass.ps1 [-Dest C:\some\folder]
param([string]$Dest = (Join-Path $PSScriptRoot "..\deps\libass"))
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest is very slow drawing progress
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$version = "0.17.4"
$name = "libass_${version}_msvc17"
$url = "https://github.com/ShiftMediaProject/libass/releases/download/$version/$name.zip"
# The release asset's digest, as GitHub's API gives it.
$sha256 = "fdc8c3c03125b35461df88c57fa90477eafdc6118893c3fff3df5b1f7f9746e2"

$done = Join-Path $Dest "ass.dll"
if (Test-Path $done) {
    "libass is already in $Dest"
    exit 0
}
if (-not (Test-Path $Dest)) { New-Item -ItemType Directory $Dest | Out-Null }
$zip = Join-Path $Dest "$name.zip"
if (-not (Test-Path $zip)) {
    "downloading $url (about 56 MB, mostly debug symbols and static libraries not kept)"
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile "$zip.part"
    Move-Item "$zip.part" $zip
}
$actual = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLowerInvariant()
if ($actual -ne $sha256) {
    Remove-Item $zip
    throw "$name.zip has sha256 $actual, not $sha256 (deleted it)"
}

# Only the 64-bit DLL and the licences; the rest of the archive is for building against it.
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead($zip)
try {
    $licences = Join-Path $Dest "licenses"
    if (-not (Test-Path $licences)) { New-Item -ItemType Directory $licences | Out-Null }
    foreach ($entry in $archive.Entries) {
        $out = $null
        if ($entry.FullName -eq "bin/x64/ass.dll") {
            $out = Join-Path $Dest "ass.dll.part"
        } elseif ($entry.FullName -like "licenses/*" -and $entry.Name) {
            $out = Join-Path $licences $entry.Name
        }
        if ($out) { [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $out, $true) }
    }
} finally {
    $archive.Dispose()
}
if (-not (Test-Path "$done.part")) { throw "$name.zip has no bin/x64/ass.dll" }
Move-Item "$done.part" $done
Remove-Item $zip
"libass $version is in $Dest (copy ass.dll next to sharpsight.exe, or set SHARPSIGHT_LIBASS_DIR=$Dest)"
