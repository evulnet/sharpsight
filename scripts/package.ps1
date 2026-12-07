# Builds the release and lays out Sharpsight for Windows: a folder, a zip of it, and (with
# -Installer, where Inno Setup's ISCC.exe is found) a per-user setup exe.
#
#   powershell -ExecutionPolicy Bypass -File scripts\package.ps1 -Ffmpeg deps\ffmpeg -Libass deps\libass [-Installer] [-NoBuild]
#
# -Ffmpeg and -Libass are the folders scripts\fetch-ffmpeg.ps1 and scripts\fetch-libass.ps1
# fill. Output goes to target\package. -Bin is where sharpsight.exe is taken from (with
# -NoBuild, a build made already, as scripts\package-msix.ps1 does); -NoZip lays out the
# folder only. Every DLL anything shipped imports is checked to be
# shipped too, or Windows' own.
param(
    [Parameter(Mandatory = $true)][string]$Ffmpeg,
    [Parameter(Mandatory = $true)][string]$Libass,
    [string]$Out = "",
    [string]$Bin = "target\release",
    [switch]$Installer,
    [switch]$NoBuild,
    [switch]$NoZip
)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root
$Ffmpeg = (Resolve-Path $Ffmpeg).Path
$Libass = (Resolve-Path $Libass).Path
if (-not $Out) { $Out = Join-Path $root "target\package" }

$version = (Select-String -Path Cargo.toml -Pattern '^version = "(.+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
"Sharpsight $version"

if (-not $NoBuild) {
    $env:SHARPSIGHT_FFMPEG_DIR = $Ffmpeg
    cargo build --release --locked -p sharpsight
    if ($LASTEXITCODE -ne 0) { throw "build failed" }
}

$dir = Join-Path $Out "Sharpsight"
if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
New-Item -ItemType Directory -Force "$dir\licenses\ffmpeg", "$dir\licenses\libass" | Out-Null
Copy-Item (Join-Path $Bin "sharpsight.exe") $dir

foreach ($n in "avformat-62", "avcodec-62", "avutil-60", "swscale-9", "swresample-6") {
    Copy-Item "$Ffmpeg\bin\$n.dll" $dir
}
Copy-Item "$Ffmpeg\LICENSE.txt" "$dir\licenses\ffmpeg\"
Copy-Item "$Libass\ass.dll" $dir
Copy-Item "$Libass\licenses\*" "$dir\licenses\libass\"

# The Visual C++ runtime, from Visual Studio's redistributables.
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -property installationPath
$crt = Get-ChildItem "$vs\VC\Redist\MSVC\*\x64\Microsoft.VC14*.CRT" -Directory | Sort-Object FullName -Descending | Select-Object -First 1
if (-not $crt) { throw "no Visual C++ redistributables under $vs" }
foreach ($n in "msvcp140", "vcruntime140", "vcruntime140_1") { Copy-Item "$($crt.FullName)\$n.dll" $dir }

Copy-Item LICENSE-MIT, LICENSE-APACHE $dir

# What's shipped, and every Rust crate compiled in (name version: licence).
$notice = Get-Content packaging\THIRD-PARTY.txt
$crates = cargo tree --locked -p sharpsight -e normal --target x86_64-pc-windows-msvc --prefix none -f "{p}: {l}" |
    ForEach-Object { $_ -replace ' \(\*\)$', '' } |
    Where-Object { $_ -notmatch '^sharpsight' } |
    ForEach-Object { $_ -replace '^(\S+) v', '$1 ' -replace ' \([^)]*\):', ':' } |
    Sort-Object -Unique
if ($LASTEXITCODE -ne 0) { throw "cargo tree failed" }
$all = $notice + @("Rust crates compiled into sharpsight.exe (name version: licence):", "") + $crates
Set-Content -Path "$dir\THIRD-PARTY.txt" -Value $all -Encoding ASCII

# Every DLL anything here imports must be here or Windows' own.
$dumpbin = Get-ChildItem "$vs\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe" | Select-Object -First 1
if ($dumpbin) {
    $have = (Get-ChildItem $dir -Filter *.dll).Name | ForEach-Object { $_.ToLower() }
    $missing = 0
    foreach ($f in Get-ChildItem $dir -Include *.exe, *.dll -Recurse) {
        foreach ($m in (& $dumpbin.FullName /nologo /dependents $f.FullName | Select-String '^\s+(\S+\.dll)$')) {
            $n = $m.Matches[0].Groups[1].Value.ToLower()
            if ($have -contains $n) { continue }
            if ($n -like "api-ms-win-*" -or (Test-Path "$env:SystemRoot\System32\$n")) { continue }
            "MISSING: $($f.Name) needs $n"
            $missing++
        }
    }
    if ($missing) { throw "$missing DLLs missing" }
} else {
    "dumpbin not found: DLLs not checked"
}

Get-ChildItem $dir -Recurse -File | Measure-Object Length -Sum | ForEach-Object { "{0} files, {1:N1} MB" -f $_.Count, ($_.Sum / 1MB) }
if ($NoZip) { return }
$zip = Join-Path $Out "Sharpsight-$version-windows-x64.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $dir -DestinationPath $zip
"zip: $zip ({0:N1} MB)" -f ((Get-Item $zip).Length / 1MB)

if ($Installer) {
    $iscc = @(
        (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $iscc) { throw "Inno Setup 6 (ISCC.exe) not found" }
    # Windows' file version is numbers only ("1.0.0-rc.1" is 1.0.0).
    $fileVersion = ($version -split '[-+]')[0]
    # NVIDIA's package, which the installer can download: the exe says where, and its checksum.
    # (It's a windowed exe: & wouldn't wait for it or catch what it prints.)
    $said = Join-Path $Out "wheel.txt"
    $p = Start-Process (Join-Path $dir "sharpsight.exe") -ArgumentList "setup", "--wheel" -Wait -PassThru -NoNewWindow -RedirectStandardOutput $said
    $wheel = @(Get-Content $said | Where-Object { $_ })
    Remove-Item $said
    if ($p.ExitCode -ne 0 -or $wheel.Count -ne 2) { throw "sharpsight setup --wheel failed" }
    & $iscc /Q "/DAppVersion=$version" "/DFileVersion=$fileVersion" "/DSourceDir=$dir" "/DVsrUrl=$($wheel[0])" "/DVsrSha256=$($wheel[1])" "/O$Out" packaging\sharpsight.iss
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed" }
    "installer: $(Join-Path $Out "Sharpsight-$version-setup.exe")"
}
