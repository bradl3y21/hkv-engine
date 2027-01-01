param(
    [string[]]$Modes = @("stock", "fp16"),
    [int]$Port = 8095,
    [int]$Ctx = 16384,
    [int]$HotWindow = 512,
    [int]$Sink = 4,
    [string]$ColdDtypeOverride = ""
)

$ErrorActionPreference = "Stop"
$root = if ($env:HKV_ROOT) { $env:HKV_ROOT } else { (Resolve-Path "$PSScriptRoot\..\..").Path }
$exe = Join-Path $root "build\bin\llama-server.exe"
$model = if ($env:HKV_MODEL) { $env:HKV_MODEL } else { "Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf" }
if ($env:HKV_CUDA_BIN) { $env:PATH = "$env:HKV_CUDA_BIN;" + $env:PATH }

New-Item -ItemType Directory -Force -Path "$root\scratch" | Out-Null

# Build a ~3.5k token filler document with a needle near the start that will fall into cold storage.
$lines = @()
$lines += "FACT_A: The code word for blue mountain is ORCHID-7412."
for ($i = 1; $i -le 200; $i++) {
    $shelf = ($i * 13) % 97
    $day = ($i % 7) + 1
    $item = $i * 37
    $lines += "Record $i : warehouse $i ships item number $item from shelf $shelf on weekday number $day. Each shipment is logged twice."
}
$doc = ($lines -join "`n")
$needlePrompt = $doc + "`n`nQuestion: What is the code word for blue mountain? Answer with only the exact code word."
$shortPrompt = "In one short sentence, what is the capital city of France?"

$results = @{}

foreach ($mode in $Modes) {
    $cold = $ColdDtypeOverride
    if (-not $cold) { $cold = if ($mode -eq "fp16") { "fp16" } else { "int8" } }

    $hkvDir = "$root\scratch\cold-$mode"
    New-Item -ItemType Directory -Force -Path $hkvDir | Out-Null

    $argList = @(
        "-m", $model,
        "-c", "$Ctx",
        "-b", "512", "-ub", "256",
        "-ctk", "q4_0", "-ctv", "q4_0",
        "--flash-attn", "on",
        "-ngl", "99",
        "--fit", "off",
        "--parallel", "1",
        "--host", "127.0.0.1", "--port", "$Port",
        "--jinja"
    )
    if ($mode -ne "stock") {
        $argList += @("--hkv-tiered", "--hkv-cold-dtype", $cold, "--hkv-hot-window", "$HotWindow", "--hkv-sink", "$Sink", "--hkv-dir", $hkvDir)
    }

    $outLog = "$root\scratch\server-$mode.out.log"
    $errLog = "$root\scratch\server-$mode.err.log"
    Remove-Item $outLog, $errLog -ErrorAction SilentlyContinue

    Write-Host "=== Starting server mode=$mode (PID tracked) ==="
    $argString = (($argList | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' ')
    $proc = Start-Process -FilePath $exe -ArgumentList $argString -PassThru -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog
    $myPid = $proc.Id
    Write-Host "Started server PID=$myPid"

    $serverResults = @{}
    try {
        $healthy = $false
        $deadline = (Get-Date).AddSeconds(240)
        while ((Get-Date) -lt $deadline) {
            if ($proc.HasExited) {
                throw "Server PID $myPid exited early with code $($proc.ExitCode). See $errLog"
            }
            try {
                $h = Invoke-RestMethod -Uri "http://127.0.0.1:${Port}/health" -TimeoutSec 3
                if ($h.status -eq "ok") { $healthy = $true; break }
            } catch {}
            Start-Sleep -Seconds 2
        }
        if (-not $healthy) { throw "Server PID $myPid did not become healthy within timeout" }
        Write-Host "Server healthy. Running prompts..."

        $prompts = [ordered]@{ short = $shortPrompt; needle = $needlePrompt }
        foreach ($key in $prompts.Keys) {
            $body = @{
                messages = @(@{ role = "user"; content = $prompts[$key] })
                max_tokens = 512
                temperature = 0.0
                cache_prompt = $false
            } | ConvertTo-Json -Depth 6

            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            try {
                $resp = Invoke-RestMethod -Uri "http://127.0.0.1:${Port}/v1/chat/completions" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 300
                $sw.Stop()
                $tokensEval = $resp.usage.prompt_tokens
                $tokensPred = $resp.usage.completion_tokens
                $predSec = $resp.timings.predicted_per_second
                $promptMs = $resp.timings.prompt_ms
                $content = $resp.choices[0].message.content
                $reasoning = $resp.choices[0].message.reasoning_content
                Write-Host ("[$mode/$key] prompt_tokens={0} completion_tokens={1} prompt_ms={2} tok_s_pred={3} wall={4:N1}s" -f $tokensEval, $tokensPred, $promptMs, $predSec, $sw.Elapsed.TotalSeconds)
                if ($reasoning) { Write-Host ("  REASONING: " + $reasoning) }
                Write-Host ("  OUTPUT: " + $content)
                $serverResults[$key] = @{
                    content = $content
                    tokens_evaluated = $tokensEval
                    tokens_predicted = $tokensPred
                    prompt_ms = $promptMs
                    predicted_per_second = $predSec
                    wall_s = $sw.Elapsed.TotalSeconds
                }
            } catch {
                Write-Host "Request '$key' FAILED: $($_.Exception.Message)"
                $serverResults[$key] = @{ error = $_.Exception.Message }
            }
        }
    } finally {
        if (-not $proc.HasExited) {
            Stop-Process -Id $myPid -Force -ErrorAction SilentlyContinue
        }
        $wait = 0
        while (-not $proc.HasExited -and $wait -lt 30) {
            Start-Sleep -Milliseconds 500
            $wait++
        }
        Write-Host "Server PID $myPid exited=$($proc.HasExited)"
    }

    $results[$mode] = $serverResults
    Start-Sleep -Seconds 3
}

$results | ConvertTo-Json -Depth 6 | Set-Content -Path "$root\scratch\smoke_results.json" -Encoding UTF8
Write-Host "Results saved to $root\scratch\smoke_results.json"
