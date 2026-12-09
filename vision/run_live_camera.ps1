# Jalankan deteksi dari kamera live dengan parameter lini konveyor.
# Contoh:
#   .\run_live_camera.ps1
#   .\run_live_camera.ps1 -Source 1
#   .\run_live_camera.ps1 -Width 1280 -Height 720 -Save
[CmdletBinding()]
param(
    [string]$Source = "0",
    [string]$Model = "best2_openvino_model",
    [string]$Device = "AUTO",
    [string]$Line = "0.6,0,0.6,1",
    [ValidateSet("any", "in", "out")]
    [string]$Direction = "out",
    [int]$VerdictDelay = 3,
    [int]$Width = 640,
    [int]$Height = 480,
    [int]$Fps = 30,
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
        "--cam-width", "$Width",
        "--cam-height", "$Height",
        "--cam-fps", "$Fps",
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
