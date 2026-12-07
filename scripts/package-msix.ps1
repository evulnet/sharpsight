# Makes the Microsoft Store package (.msix): a build with the store feature (no update
# check, and no registering: the package offers Sharpsight for video files), laid out as
# scripts\package.ps1 lays out the zip, with the manifest and the tiles.
#
#   powershell -ExecutionPolicy Bypass -File scripts\package-msix.ps1 -Ffmpeg deps\ffmpeg -Libass deps\libass [-TestSign]
#
# -Name, -Publisher and -PublisherDisplayName are the app's identity from Partner Center
# (Product management > Product identity); the defaults are Sharpsight's. The Store signs
# the package itself; -TestSign signs it with a self-signed certificate instead, to
# install it on this PC for testing (see the end). Needs the Windows SDK, or makeappx
# and signtool on PATH. Output goes to target\store.
#
# NVIDIA's VFX SDK isn't in the package: as in every build, Sharpsight downloads it from
# NVIDIA when asked to set VSR up.

param(
    [Parameter(Mandatory = $true)][string]$Ffmpeg,
    [Parameter(Mandatory = $true)][string]$Libass,
    [string]$Name = "Palmatum.Sharpsight",
    [string]$Publisher = "CN=A5B09595-F75D-429E-82CD-5B6F79A0FA7D",
    [string]$PublisherDisplayName = "Palmatum",
    [string]$Version = "",
    [switch]$TestSign
)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root
Add-Type -AssemblyName System.Drawing
$Ffmpeg = (Resolve-Path $Ffmpeg).Path
$Libass = (Resolve-Path $Libass).Path

# On PATH, else the newest in the Windows SDK.
function Find-SdkTool($exe) {
    $onPath = Get-Command $exe -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    $kits = Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin"
    $tool = Get-ChildItem -Path $kits -Filter $exe -Recurse -ErrorAction SilentlyContinue |
        Where-Object { $_.Directory.Name -eq "x64" } | Sort-Object FullName -Descending | Select-Object -First 1
    if (-not $tool) { throw "$exe not found: install the Windows SDK" }
    return $tool.FullName
}

# The Store wants four numbers ending in 0: 1.0.5 -> 1.0.5.0. A release candidate gets the
# version it's a candidate for (1.1.0-rc.1 -> 1.1.0.0); once one is in the Store, the next
# upload needs a higher version.
if (-not $Version) {
    $m = Select-String -Path Cargo.toml -Pattern '^version = "([0-9.]+)[-"]' | Select-Object -First 1
    $Version = $m.Matches[0].Groups[1].Value + ".0"
}

# Built here, always (a build without the store feature checks GitHub for updates), into
# a target of its own so target\release stays the ordinary build.
$env:SHARPSIGHT_FFMPEG_DIR = $Ffmpeg
$env:SHARPSIGHT_LIBASS_DIR = $Libass
cargo build --release --locked -p sharpsight --features store --target-dir target-store
if ($LASTEXITCODE -ne 0) { throw "build failed" }

$out = Join-Path $root "target\store"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "package.ps1") `
    -Ffmpeg $Ffmpeg -Libass $Libass -Out $out -Bin "target-store\release" -NoBuild -NoZip
if ($LASTEXITCODE -ne 0) { throw "package.ps1 failed" }
$layout = Join-Path $out "Sharpsight"
New-Item -ItemType Directory -Force "$layout\Assets" | Out-Null

# The tiles and logos, from the icon.
$icon = [System.Drawing.Image]::FromFile((Join-Path $root "sharpsight\assets\icon.png"))
function Save-Logo($file, $w, $h) {
    $bmp = New-Object System.Drawing.Bitmap $w, $h
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
    $g.Clear([System.Drawing.Color]::Transparent)
    $side = [Math]::Min($w, $h)
    $g.DrawImage($icon, [int](($w - $side) / 2), [int](($h - $side) / 2), $side, $side)
    $g.Dispose()
    $bmp.Save("$layout\Assets\$file", [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
}
Save-Logo "Square44x44Logo.png" 44 44
Save-Logo "Square150x150Logo.png" 150 150
Save-Logo "Wide310x150Logo.png" 310 150
Save-Logo "StoreLogo.png" 50 50
$icon.Dispose()

# The file types: the ones `register` offers Sharpsight for (register::EXTENSIONS).
$src = Get-Content -Raw "sharpsight\src\register.rs"
$m = [regex]::Match($src, 'pub const EXTENSIONS: &\[&str\] = &\[([^\]]*)\]')
if (-not $m.Success) { throw "EXTENSIONS not found in register.rs" }
$types = [regex]::Matches($m.Groups[1].Value, '"([a-z0-9]+)"') | ForEach-Object { $_.Groups[1].Value }
if ($types.Count -lt 10) { throw "only $($types.Count) file types found in register.rs" }
$fileTypes = ($types | ForEach-Object { "              <uap:FileType>.$_</uap:FileType>" }) -join "`r`n"

$manifest = Get-Content -Raw "packaging\msix\AppxManifest.xml"
$manifest = $manifest.Replace("@NAME@", $Name).Replace("@PUBLISHER@", [Security.SecurityElement]::Escape($Publisher))
$manifest = $manifest.Replace("@PUBLISHER_DISPLAY_NAME@", [Security.SecurityElement]::Escape($PublisherDisplayName))
$manifest = $manifest.Replace("@VERSION@", $Version).Replace("@FILE_TYPES@", $fileTypes)
[IO.File]::WriteAllText("$layout\AppxManifest.xml", $manifest, (New-Object Text.UTF8Encoding $false))

$msix = Join-Path $out "Sharpsight-$Version-store.msix"
& (Find-SdkTool "makeappx.exe") pack /o /d $layout /p $msix
if ($LASTEXITCODE -ne 0) { throw "makeappx failed" }

if ($TestSign) {
    $cert = Get-ChildItem Cert:\CurrentUser\My | Where-Object { $_.Subject -eq $Publisher } | Select-Object -First 1
    if (-not $cert) {
        $cert = New-SelfSignedCertificate -Type Custom -Subject $Publisher -KeyUsage DigitalSignature `
            -CertStoreLocation Cert:\CurrentUser\My -FriendlyName "Sharpsight test signing" `
            -TextExtension @("2.5.29.37={text}1.3.6.1.5.5.7.3.3", "2.5.29.19={text}")
    }
    & (Find-SdkTool "signtool.exe") sign /fd SHA256 /sha1 $cert.Thumbprint $msix
    if ($LASTEXITCODE -ne 0) { throw "signtool failed" }
    $cer = [IO.Path]::ChangeExtension($msix, ".cer")
    Export-Certificate -Cert $cert -FilePath $cer | Out-Null
    Write-Host "To install it here, trust the certificate once (as administrator):"
    Write-Host "  Import-Certificate -FilePath `"$cer`" -CertStoreLocation Cert:\LocalMachine\TrustedPeople"
    Write-Host "then: Add-AppxPackage `"$msix`""
}
Write-Host "made $msix (version $Version)"
