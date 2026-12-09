# Jalankan uji deteksi pada video contoh dengan parameter lini konveyor.
# Contoh:
#   .\run_video_test.ps1
#   .\run_video_test.ps1 -Save
#   .\run_video_test.ps1 -Source "video.mp4" -NoShow
[CmdletBinding()]
param(
    [string]$Model = "best2_openvino_model",
    [string]$Source = "konveyor_sample.mp4",
    [string]$Device = "AUTO",
    [string]$Line = "0.6,0,0.6,1",
    [ValidateSet("any", "in", "out")]
    [string]$Direction = "out",
    [int]$VerdictDelay = 3,
    [int]$MaxFrames = 0,
    [string]$Python = "",
    [switch]$Save,
    [switch]$NoShow,
    [switch]$NoNotgoodSnapshot,
    [switch]$MqttPrintPayload
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $root
try {
    if ([string]::IsNullOrWhiteSpace($Python)) {
        $venvPython = Join-Path $root "venv\Scripts\python.exe"
        $Python = if (Test-Path $venvPython) { $venvPython } else { "python" }
    }

    $cliArgs = @(
        "count_openvino_v2_quality.py",
        "--model", $Model,
        "--source", $Source,
        "--device", $Device,
        "--bottle-class", "botol",
        "--label-class", "label",
        "--one-way"
    )
    # Garis/arah/verdict-delay mengikuti vision_config.json, kecuali operator memberi parameter.
    if ($PSBoundParameters.ContainsKey("Line")) { $cliArgs += @("--line", $Line) }
    if ($PSBoundParameters.ContainsKey("Direction")) { $cliArgs += @("--direction", $Direction) }
    if ($PSBoundParameters.ContainsKey("VerdictDelay")) { $cliArgs += @("--verdict-delay", "$VerdictDelay") }
    if (-not $NoShow) { $cliArgs += "--show" }
    if ($Save) { $cliArgs += "--save" }
    if ($NoNotgoodSnapshot) { $cliArgs += "--no-notgood-snapshot" }
    if ($MqttPrintPayload) { $cliArgs += "--mqtt-print-payload" }
    if ($MaxFrames -gt 0) { $cliArgs += @("--max-frames", "$MaxFrames") }

    Write-Host "[run] $Python $($cliArgs -join ' ')"
    & $Python @cliArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
