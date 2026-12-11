# Compiles Sharpsight's CUDA kernels (crates/ss-cuda/kernels/*.cu) to PTX, which is kept in
# the repo so building Sharpsight doesn't need the CUDA toolkit. PTX for compute 7.5 runs on
# every GPU from Turing on: the driver compiles it for the GPU it finds.
# Needs the CUDA toolkit and Visual Studio's C++ tools (nvcc uses them to preprocess).
param([string]$Cuda = $env:CUDA_PATH)
$ErrorActionPreference = "Stop"
if (-not $Cuda) { $Cuda = (Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" | Sort-Object Name | Select-Object -Last 1).FullName }
$nvcc = Join-Path $Cuda "bin\nvcc.exe"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
$dir = Join-Path $PSScriptRoot "..\crates\ss-cuda\kernels"
# Each .cu as it is, then the ones built again with other weights: (source, defines, PTX).
$jobs = @(Get-ChildItem $dir -Filter *.cu | ForEach-Object { , @($_.Name, "", [IO.Path]::ChangeExtension($_.Name, ".ptx")) })
$jobs += , @("upscale.cu", "-DUPSCALE_FULL", "upscale_full.ptx")
$jobs += , @("deblur.cu", "-DDENOISE", "denoise.ptx")
# The networks again for compute 8.0 on (RTX 30 and newer): m16n8k16 products (nnconv.cuh's
# NN_K16), picked when the GPU has them.
$jobs += , @("upscale.cu", "-DNN_K16=1", "upscale_k16.ptx")
$jobs += , @("upscale.cu", "-DUPSCALE_FULL -DNN_K16=1", "upscale_full_k16.ptx")
$jobs += , @("deblur.cu", "-DNN_K16=1", "deblur_k16.ptx")
$jobs += , @("deblur.cu", "-DDENOISE -DNN_K16=1", "denoise_k16.ptx")
foreach ($j in $jobs) {
    $cu = Join-Path $dir $j[0]
    $ptx = Join-Path $dir $j[2]
    $arch = if ($j[2] -like "*_k16.ptx") { "compute_80" } else { "compute_75" }
    cmd /c "`"$vcvars`" >nul && `"$nvcc`" -ptx -arch=$arch -O3 -allow-unsupported-compiler $($j[1]) -o `"$ptx`" `"$cu`""
    if ($LASTEXITCODE -ne 0) { throw "nvcc failed on $($j[0]) $($j[1])" }
    "built $($j[2])"
}
