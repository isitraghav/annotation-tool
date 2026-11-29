<#
.SYNOPSIS
  Cuts a signed Annotation Tool release: bumps the version, builds the frozen
  bundle, zips it, signs it, and drops it in deploy/annotation-tool-releases/.

.DESCRIPTION
  The tool ships as one installer carrying everything - torch, PyQt5, rasterio,
  the DJI SDK, the model weights. That makes every release a multi-GB download
  for anyone updating, which is the trade for having a single artifact.

  Ships as a zip rather than an installer: zipping the bundle takes ~30s where
  building an installer took ~150s, and the app replaces itself on update
  anyway. Needs uv; uses 7-Zip when present (multithreaded, much faster) and
  falls back to .NET zip otherwise. Publishing is not automated - it needs an
  admin login on sylo.cloud.

.EXAMPLE
  .\deploy\release-annotation-tool.ps1 -Notes "Fix polygon snapping"

.EXAMPLE
  .\deploy\release-annotation-tool.ps1 -Bump minor

.EXAMPLE
  .\deploy\release-annotation-tool.ps1 -DryRun
#>
[CmdletBinding()]
param(
    [ValidateSet('patch', 'minor', 'major')]
    [string]$Bump = 'patch',

    [string]$Version,

    [string]$Notes = '',

    [string]$KeyPath = (Join-Path $HOME '.sylo\annotation-tool-ed25519.pem'),

    # Reuse an existing dist/ instead of rebuilding - for retrying a failed
    # installer or signing step without paying for PyInstaller again.
    [switch]$SkipBuild,

    # Throw away PyInstaller's cached dependency graph. Costs minutes; needed
    # only after changing the spec's collection logic.
    [switch]$Clean,

    # Compress harder. Roughly triples the zip step to save ~5% of the download.
    [switch]$MaxCompress,

    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ToolDir = Join-Path $RepoRoot 'annotation-tool'
$VersionFile = Join-Path $ToolDir 'annotation_tool\version.py'
$SignScript = Join-Path $PSScriptRoot 'annotation-tool\sign_release.py'
# PyInstaller builds outside the repo (see build_exe.py): the repo lives in
# OneDrive, and writing 1.1GB there twice costs minutes to sync and rescan.
$BuildRoot = if ($env:SYLO_BUILD_DIR) { $env:SYLO_BUILD_DIR } else { Join-Path $env:LOCALAPPDATA 'sylo-annotation-build' }
$BundleDir = Join-Path $BuildRoot 'dist\ThermalAnnotationTool'
$ReleasesDir = Join-Path $PSScriptRoot 'annotation-tool-releases'

function Write-Step($msg) { Write-Host "==> $msg" -ForegroundColor Cyan }
function Write-Note($msg) { Write-Host "    $msg" -ForegroundColor DarkGray }

function Get-PyVersion($file) {
    $line = Select-String -Path $file -Pattern '^__version__\s*=\s*"(\d+\.\d+\.\d+)"' | Select-Object -First 1
    if (-not $line) { throw "Could not read __version__ from $file" }
    return $line.Matches[0].Groups[1].Value
}

function Step-Version($current, $part) {
    $n = $current.Split('.') | ForEach-Object { [int]$_ }
    switch ($part) {
        'major' { return "$($n[0] + 1).0.0" }
        'minor' { return "$($n[0]).$($n[1] + 1).0" }
        'patch' { return "$($n[0]).$($n[1]).$($n[2] + 1)" }
    }
}

function Test-Newer($candidate, $current) {
    $a = $candidate.Split('.') | ForEach-Object { [int]$_ }
    $b = $current.Split('.') | ForEach-Object { [int]$_ }
    for ($i = 0; $i -lt 3; $i++) {
        if ($a[$i] -ne $b[$i]) { return $a[$i] -gt $b[$i] }
    }
    return $false
}

# -- Preflight ----------------------------------------------------------------

foreach ($f in @($VersionFile, $SignScript)) {
    if (-not (Test-Path $f)) { throw "Missing $f" }
}
if (-not (Test-Path $KeyPath)) {
    throw @"
Signing key not found: $KeyPath
Every installed tool verifies updates against the public half of this key, so an
unsigned build cannot be installed by anyone. Restore your backup, or pass
-KeyPath. To create a first key:
  uv run deploy\annotation-tool\sign_release.py keygen $KeyPath
"@
}

# 7-Zip is optional but worth finding: it zips the 1.1GB bundle in ~30s where
# .NET's single-threaded zip takes ~100s and compresses worse.
$sevenZip = (Get-Command 7z.exe -ErrorAction SilentlyContinue).Source
if (-not $sevenZip) {
    foreach ($candidate in @("$env:ProgramFiles\7-Zip\7z.exe", "$HOME\scoop\shims\7z.exe")) {
        if (Test-Path $candidate) { $sevenZip = $candidate; break }
    }
}

# uv owns the build environment: build_exe.py and sign_release.py both carry
# PEP 723 dependency blocks, so `uv run` resolves and caches everything the
# build needs (PyInstaller, the CPU torch wheels, the signing library) instead
# of depending on whatever happens to be installed system-wide.
$uvPath = (Get-Command uv.exe -ErrorAction SilentlyContinue).Source
if (-not $uvPath) {
    foreach ($candidate in @("$HOME\\.local\\bin\\uv.exe", "$HOME\\.cargo\\bin\\uv.exe")) {
        if (Test-Path $candidate) { $uvPath = $candidate; break }
    }
}
$uvMissingMessage = "uv not found - install it with:  winget install astral-sh.uv   (or see https://docs.astral.sh/uv/)"
if (-not $uvPath -and -not $DryRun) { throw $uvMissingMessage }

$current = Get-PyVersion $VersionFile

if ($Version) {
    if ($Version -notmatch '^\d+\.\d+\.\d+$') { throw "-Version must look like 1.2.3, got '$Version'" }
    $next = $Version
} else {
    $next = Step-Version $current $Bump
}
if (-not (Test-Newer $next $current)) { throw "Refusing to release $next - it is not newer than $current." }

$outDir = Join-Path $ReleasesDir $next

Write-Step "Release plan"
Write-Note "version     : $current -> $next"
Write-Note "signing key : $KeyPath"
Write-Note "zip         : $(if ($sevenZip) { "7-Zip ($sevenZip)" } else { '.NET (slower; install 7-Zip to speed this up)' })"
Write-Note "artifacts   : $outDir"
Write-Note "build dir   : $BuildRoot"
Write-Note "build       : $(if ($SkipBuild) { 'reusing dist/' } elseif ($Clean) { 'full rebuild (-Clean)' } else { 'incremental (cached analysis)' })"
Write-Note "compression : $(if ($MaxCompress) { 'maximum (slow)' } else { 'balanced' })"
if ($SkipBuild) { Write-Note "reusing the existing dist/ instead of rebuilding" }

Write-Note "uv          : $(if ($uvPath) { $uvPath } else { 'NOT FOUND' })"

if ($DryRun) {
    if (-not $uvPath) { Write-Host $uvMissingMessage -ForegroundColor Yellow }
    Write-Host "`nDry run - nothing was changed." -ForegroundColor Yellow
    return
}

# -- Bump ---------------------------------------------------------------------

# Two releases building at once share annotation-tool\build and dist, and
# silently corrupt each other's output. One at a time.
$lockFile = Join-Path $ToolDir '.release-lock'
if (Test-Path $lockFile) {
    $holder = Get-Content $lockFile -Raw
    throw "Another release appears to be running ($($holder.Trim())). If that is stale, delete $lockFile."
}
Set-Content -Path $lockFile -Value "pid $PID, started $(Get-Date -Format s)" -Encoding ascii

Write-Step "Bumping version to $next"
$versionText = Get-Content $VersionFile -Raw
$versionText = $versionText -replace '(?m)^__version__\s*=\s*"[\d.]+"', "__version__ = `"$next`""
# WriteAllText: Set-Content -Encoding utf8 prepends a BOM on PS 5.1, and that
# would land in a Python source file.
[System.IO.File]::WriteAllText($VersionFile, $versionText, (New-Object System.Text.UTF8Encoding($false)))

try {
    # -- Build ----------------------------------------------------------------
    if (-not $SkipBuild) {
        Write-Step "Building frozen bundle (uv resolves deps on first run; several minutes)"
        Push-Location $ToolDir
        try {
            if ($Clean) { & $uvPath run build_exe.py --clean } else { & $uvPath run build_exe.py }
            if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed with exit code $LASTEXITCODE" }
        } finally {
            Pop-Location
        }
    }
    if (-not (Test-Path (Join-Path $BundleDir 'ThermalAnnotationTool.exe'))) {
        throw "No frozen bundle at $BundleDir - run without -SkipBuild (or set SYLO_BUILD_DIR to where one exists)."
    }

    # -- Package ---------------------------------------------------------------
    if (-not (Test-Path $outDir)) { New-Item -ItemType Directory -Path $outDir -Force | Out-Null }

    $archive = Join-Path $outDir "SyloAnnotationTool_${next}_x64.zip"
    if (Test-Path $archive) { Remove-Item $archive -Force }

    Write-Step "Zipping bundle"
    $zipStopwatch = [Diagnostics.Stopwatch]::StartNew()
    if ($sevenZip) {
        # -mx5 balanced, -mx9 for -MaxCompress; -mmt spreads it across cores,
        # which is the whole reason this beats the .NET path.
        $level = if ($MaxCompress) { '-mx9' } else { '-mx5' }
        & $sevenZip a -tzip $level -mmt=on -bso0 -bsp0 $archive "$BundleDir\*"
        if ($LASTEXITCODE -ne 0) { throw "7-Zip failed with exit code $LASTEXITCODE" }
    } else {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $level = if ($MaxCompress) {
            [System.IO.Compression.CompressionLevel]::Optimal
        } else {
            [System.IO.Compression.CompressionLevel]::Fastest
        }
        # includeBaseDirectory=$false: the zip holds the bundle's contents, so
        # extracting it over an install replaces files in place.
        [System.IO.Compression.ZipFile]::CreateFromDirectory($BundleDir, $archive, $level, $false)
    }
    $zipStopwatch.Stop()
    if (-not (Test-Path $archive)) { throw "Zip not found at $archive" }
    Write-Note ("zipped in {0:N0}s" -f $zipStopwatch.Elapsed.TotalSeconds)

    Write-Step "Signing"
    & $uvPath run $SignScript sign $archive $KeyPath "$archive.sig"
    if ($LASTEXITCODE -ne 0) { throw "signing failed with exit code $LASTEXITCODE" }
} catch {
    # Put the version back so a failed release does not burn a version number.
    $text = Get-Content $VersionFile -Raw
    $text = $text -replace '(?m)^__version__\s*=\s*"[\d.]+"', "__version__ = `"$current`""
    [System.IO.File]::WriteAllText($VersionFile, $text, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "Release failed - version reverted to $current." -ForegroundColor Red
    throw
} finally {
    Remove-Item $lockFile -Force -ErrorAction SilentlyContinue
}

# -- Report -------------------------------------------------------------------

$size = (Get-Item $archive).Length
$sha = (Get-FileHash $archive -Algorithm SHA256).Hash

[ordered]@{
    tool      = 'annotation-tool'
    version   = $next
    target    = 'windows-x86_64'
    notes     = $Notes
    artifact  = (Split-Path $archive -Leaf)
    sizeBytes = $size
    sha256    = $sha
    builtAt   = (Get-Date).ToString('s')
} | ConvertTo-Json | Set-Content -Path (Join-Path $outDir 'release.json') -Encoding utf8

Write-Host ""
Write-Step "Release $next ready"
Write-Note ("archive   : {0} ({1:N1} MB)" -f $archive, ($size / 1MB))
Write-Note "signature : $archive.sig"
Write-Note "sha256    : $sha"
Write-Host ""
Write-Host "Publish it (needs an admin login - not automated):" -ForegroundColor Yellow
Write-Host "  1. sylo.cloud -> Admin Settings -> Desktop Tools -> Annotation Tool"
Write-Host "  2. Version $next, notes, then pick both files above"
Write-Host "  3. Upload & publish. Running tools offer it on next launch."
Write-Host ""
Write-Host "Commit the version bump so the repo matches what shipped:" -ForegroundColor Yellow
Write-Host "  git add annotation-tool/annotation_tool/version.py && git commit -m `"chore(annotation-tool): release $next`""
