param(
    [string]$ColdDtype = "int8",
    [ValidateSet("f16", "cache")][string]$StageDtype = "f16",
    [int]$HotWindow = 512,
    [int]$Sink = 4,
    [int]$Ctx = 32768,
    [string]$KvType = "f16",
    [int]$L2Tokens = 0,
    [int]$ResidualTokens = 0,
    [int]$Port = 8095,
    [switch]$Stock
)

$ErrorActionPreference = "Stop"
$root = if ($env:HKV_ROOT) { $env:HKV_ROOT } else { (Resolve-Path "$PSScriptRoot\..\..").Path }
$exe = Join-Path $root "build\bin\llama-server.exe"
$model = if ($env:HKV_MODEL) { $env:HKV_MODEL } else { "Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf" }
if ($env:HKV_CUDA_BIN) { $env:PATH = "$env:HKV_CUDA_BIN;" + $env:PATH }

$coldDir = Join-Path $root "scratch\cold-manual"
New-Item -ItemType Directory -Force -Path $coldDir | Out-Null

$args = @(
    "-m", $model,
    "-c", "$Ctx",
    "-b", "512", "-ub", "512",
    "-ctk", $KvType, "-ctv", $KvType,
    "--flash-attn", "on",
    "-ngl", "99",
    "--fit", "off",
    "--parallel", "1",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--jinja"
)

if (-not $Stock) {
    $args += @(
        "--hkv-tiered",
        "--hkv-cold-dtype", $ColdDtype,
        "--hkv-stage-dtype", $StageDtype,
        "--hkv-hot-window", "$HotWindow",
        "--hkv-sink", "$Sink",
        "--hkv-dir", $coldDir
    )
    if ($L2Tokens -gt 0) {
        $args += @("--hkv-l2-tokens", "$L2Tokens")
    }
    if ($ResidualTokens -gt 0) {
        $args += @("--hkv-residual-tokens", "$ResidualTokens")
    }
}

& $exe @args
