# Download a sweep's packed results from Iridis and unpack them into runs/flow/ on this PC.
# Edit the settings, then run from anywhere:
#     powershell -File hpc\download_results.ps1
# Uses Windows' built-in OpenSSH scp and tar, and the same "iridis" SSH alias as RLGustControl
# (~/.ssh/config: HostName = a login node, User, IdentityFile). Needs campus network or the university VPN.

# ------------------------------------------------------------ settings
$HostAlias  = "iridis"
$RemoteRepo = "foilprint"          # TODO: the repo's path on Iridis, relative to your home folder (or absolute)
$RunName    = "full-sweep2"        # the sweep's run_name
$WithModels = $false               # $true also downloads <run>-models.tar.gz (~3 MB per trained model)
# ---------------------------------------------------------------------

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$local = Join-Path $repo "results"
$runs = Join-Path $repo "runs\flow"
New-Item -ItemType Directory -Force $local, $runs | Out-Null

$archives = @("$RunName-results.tar.gz")
if ($WithModels) { $archives += "$RunName-models.tar.gz" }

foreach ($name in $archives) {
    $target = Join-Path $local $name
    Write-Host "Downloading $name ..."
    scp "${HostAlias}:$RemoteRepo/results/$name" $target
    if ($LASTEXITCODE -ne 0) { throw "scp failed for $name (is the pack step done? is the VPN on?)" }
    tar -xzf $target -C $runs
    if ($LASTEXITCODE -ne 0) { throw "could not unpack $target" }
}

$summary = Join-Path $runs "$RunName\results.md"
Write-Host "`nUnpacked into $(Join-Path $runs $RunName)"
if (Test-Path $summary) { Get-Content $summary -Encoding UTF8 }
