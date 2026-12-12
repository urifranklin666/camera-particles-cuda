# Installs Camera Particles (CUDA) for OBS Studio on Windows x64.
# Written for Windows PowerShell 5.1, which every supported Windows release includes.
[CmdletBinding()]
param(
    [switch]$Uninstall,
    [switch]$SkipObsCheck,
    [string]$PluginsDir,
    [string]$CacheDir
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-StrictMode -Version 2

$pluginName = 'camera-particles-cuda'
# tracking.cpp loads these by name. Keep the two lists the same.
$runtimeLibraries = @(
    'onnxruntime.dll', 'onnxruntime_providers_shared.dll', 'onnxruntime_providers_cuda.dll',
    'nvrtc64_120_0.dll', 'nvrtc-builtins64_129.dll', 'cudart64_12.dll', 'nvJitLink_120_0.dll',
    'cublasLt64_12.dll', 'cublas64_12.dll', 'curand64_10.dll', 'cufft64_11.dll',
    'cudnn64_9.dll', 'cudnn_ops64_9.dll', 'cudnn_cnn64_9.dll', 'cudnn_adv64_9.dll',
    'cudnn_graph64_9.dll', 'cudnn_heuristic64_9.dll', 'cudnn_engines_precompiled64_9.dll',
    'cudnn_engines_runtime_compiled64_9.dll', 'cudnn_engines_tensor_ir64_9.dll', 'cudnn_ext64_9.dll'
)
# scripts/fetch-dependencies.sh pins the same files for Linux.
$zoo = 'https://huggingface.co/opencv/opencv_zoo/resolve/d4938dfc9d4ec5d098bfa33e98b3f3345a236586/models'
$models = @(
    @{ Name = 'rvm_mobilenetv3_fp32.onnx'
       Url = 'https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx'
       Hash = '88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828' },
    @{ Name = 'palm_detection_mediapipe_2023feb.onnx'
       Url = "$zoo/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx"
       Hash = '78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c' },
    @{ Name = 'handpose_estimation_mediapipe_2023feb.onnx'
       Url = "$zoo/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx"
       Hash = 'db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c' },
    @{ Name = 'face_detection_yunet_2023mar.onnx'
       Url = "$zoo/face_detection_yunet/face_detection_yunet_2023mar.onnx"
       Hash = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4' }
)

function Test-Hash([string]$Path, [string]$Hash) {
    return (Test-Path -LiteralPath $Path -PathType Leaf) -and
        ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $Hash)
}

function Get-Verified([string]$Url, [string]$Path, [string]$Hash) {
    if (Test-Hash $Path $Hash) { return }
    $partial = "$Path.part"
    Invoke-WebRequest -Uri $Url -OutFile $partial -UseBasicParsing
    if (-not (Test-Hash $partial $Hash)) {
        Remove-Item -LiteralPath $partial -Force
        throw "Checksum mismatch for $Url"
    }
    Move-Item -LiteralPath $partial -Destination $Path -Force
}

function Get-ObsVersion {
    $candidates = @()
    foreach ($key in 'HKLM:\SOFTWARE\OBS Studio', 'HKLM:\SOFTWARE\WOW6432Node\OBS Studio') {
        try {
            $candidates += (Get-ItemProperty -LiteralPath $key -ErrorAction Stop).'(default)'
        } catch { }
    }
    if ($env:ProgramFiles) { $candidates += (Join-Path $env:ProgramFiles 'obs-studio') }
    foreach ($directory in $candidates) {
        if (-not $directory) { continue }
        $binary = Join-Path $directory 'bin\64bit\obs64.exe'
        if (Test-Path -LiteralPath $binary) {
            return (Get-Item -LiteralPath $binary).VersionInfo.ProductVersion
        }
    }
    return $null
}

function Install-Runtime([string]$Runtime, [string]$Lock, [string]$Cache) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    New-Item -ItemType Directory -Path $Runtime, $Cache -Force | Out-Null
    foreach ($line in Get-Content -LiteralPath $Lock) {
        if ($line -notmatch '^(\S+)==(\S+) --hash=sha256:([0-9a-f]{64})$') { continue }
        $name = $Matches[1]; $version = $Matches[2]; $hash = $Matches[3]
        $release = Invoke-RestMethod -Uri "https://pypi.org/pypi/$name/$version/json" -UseBasicParsing
        $file = @($release.urls | Where-Object { $_.digests.sha256 -eq $hash })
        if ($file.Count -ne 1) { throw "PyPI has no $name $version file with the pinned checksum" }
        $megabytes = [math]::Round($file[0].size / 1MB)
        Write-Host "Downloading $name $version ($megabytes MB)"
        $wheel = Join-Path $Cache $file[0].filename
        Get-Verified $file[0].url $wheel $hash
        $archive = [System.IO.Compression.ZipFile]::OpenRead($wheel)
        try {
            foreach ($entry in $archive.Entries) {
                if ($entry.FullName -match '^(onnxruntime/capi|nvidia/[^/]+/bin)/[^/]+$' -and
                    $runtimeLibraries -contains $entry.Name) {
                    [System.IO.Compression.ZipFileExtensions]::ExtractToFile(
                        $entry, (Join-Path $Runtime $entry.Name), $true)
                }
            }
        } finally {
            $archive.Dispose()
        }
        # The wheels total about 2 GB. Remove each one after its libraries are in place.
        Remove-Item -LiteralPath $wheel -Force
    }
    foreach ($library in $runtimeLibraries) {
        if (-not (Test-Path -LiteralPath (Join-Path $Runtime $library))) {
            throw "The pinned wheels did not provide $library"
        }
    }
}

try {
    if (-not $PluginsDir) {
        if (-not $env:ProgramData) { throw 'Pass -PluginsDir. This system has no ProgramData folder.' }
        $PluginsDir = Join-Path $env:ProgramData 'obs-studio\plugins'
    }
    if (-not $CacheDir) {
        $CacheDir = Join-Path ([System.IO.Path]::GetTempPath()) "$pluginName-downloads"
    }
    $destination = Join-Path $PluginsDir $pluginName
    $module = Join-Path $destination "bin\64bit\$pluginName.dll"

    if (Get-Process -Name obs64 -ErrorAction SilentlyContinue) {
        throw 'Close OBS Studio, then run the installer again.'
    }

    if ($Uninstall) {
        if (Test-Path -LiteralPath $module) {
            Remove-Item -LiteralPath $destination -Recurse -Force
            Write-Host "Removed $destination"
        } else {
            Write-Host "No installation to remove at $destination"
        }
        exit 0
    }

    if (-not [Environment]::Is64BitOperatingSystem) { throw 'This release requires 64-bit Windows.' }
    if (-not $SkipObsCheck) {
        $obsVersion = Get-ObsVersion
        if (-not $obsVersion) {
            Write-Warning 'Could not find OBS Studio. This release was built for OBS Studio 33.x.'
        } elseif ($obsVersion -notmatch '^33\.') {
            throw "Found OBS Studio $obsVersion. This release requires 33.x. Pass -SkipObsCheck to install anyway."
        }
    }
    if ($env:SystemRoot -and -not (Test-Path -LiteralPath (Join-Path $env:SystemRoot 'System32\nvcuda.dll'))) {
        Write-Warning 'No NVIDIA driver found. The filter needs an NVIDIA GPU to track and passes the camera through without one.'
    }

    $root = $PSScriptRoot
    $payload = Join-Path $root "payload\$pluginName"
    $lock = Join-Path $root 'requirements-runtime-windows.lock'
    foreach ($required in (Join-Path $payload "bin\64bit\$pluginName.dll"), $lock, (Join-Path $root 'VERSION')) {
        if (-not (Test-Path -LiteralPath $required)) { throw "Missing installer file: $required" }
    }
    $version = (Get-Content -LiteralPath (Join-Path $root 'VERSION') -TotalCount 1).Trim()

    New-Item -ItemType Directory -Path $PluginsDir -Force | Out-Null
    $stage = Join-Path $PluginsDir ".$pluginName.new"
    $previous = Join-Path $PluginsDir ".$pluginName.old"
    foreach ($leftover in $stage, $previous) {
        if (Test-Path -LiteralPath $leftover) { Remove-Item -LiteralPath $leftover -Recurse -Force }
    }
    Copy-Item -LiteralPath $payload -Destination $stage -Recurse
    foreach ($file in 'VERSION', 'LICENSE', 'THIRD-PARTY-NOTICES.md') {
        Copy-Item -LiteralPath (Join-Path $root $file) -Destination $stage
    }

    # An update keeps the installed runtime when its pinned versions are unchanged.
    $lockHash = (Get-FileHash -LiteralPath $lock -Algorithm SHA256).Hash
    $runtime = Join-Path $stage 'bin\64bit\runtime'
    $installedRuntime = Join-Path $destination 'bin\64bit\runtime'
    $marker = Join-Path $installedRuntime '.camera-particles-runtime'
    if ((Test-Path -LiteralPath $marker) -and ((Get-Content -LiteralPath $marker -TotalCount 1) -eq $lockHash)) {
        Move-Item -LiteralPath $installedRuntime -Destination $runtime
    } else {
        Write-Host 'Downloading the ONNX Runtime and NVIDIA libraries. They need about 3 GB of disk space.'
        Install-Runtime $runtime $lock $CacheDir
        Set-Content -LiteralPath (Join-Path $runtime '.camera-particles-runtime') -Value $lockHash
    }

    $modelDir = Join-Path $stage 'data\models'
    New-Item -ItemType Directory -Path $modelDir -Force | Out-Null
    foreach ($model in $models) {
        Write-Host "Downloading $($model.Name)"
        Get-Verified $model.Url (Join-Path $modelDir $model.Name) $model.Hash
    }

    if (Test-Path -LiteralPath $destination) { Move-Item -LiteralPath $destination -Destination $previous }
    Move-Item -LiteralPath $stage -Destination $destination
    if (Test-Path -LiteralPath $previous) { Remove-Item -LiteralPath $previous -Recurse -Force }
    if (Test-Path -LiteralPath $CacheDir) { Remove-Item -LiteralPath $CacheDir -Recurse -Force }
    Write-Host "Installed Camera Particles (CUDA) $version. Launch OBS and add it under Effect Filters."
} catch {
    Write-Host "Installation failed: $($_.Exception.Message)" -ForegroundColor Red
    if ($_.Exception -is [System.UnauthorizedAccessException]) {
        Write-Host 'Run install.cmd from an administrator Command Prompt if the plugin folder is protected.'
    }
    exit 1
}
