# irm https://eshkol.ai/install.ps1 | iex
# Saved script: .\install.ps1 -Variant xla -Prefix 'C:\Tools\Eshkol'
[CmdletBinding()]
param(
    [ValidatePattern('^v[0-9][A-Za-z0-9._-]*$')]
    [string]$Version = 'v1.4.0-connection',
    [ValidateSet('lite', 'xla', 'cuda')]
    [string]$Variant = 'lite',
    [string]$Prefix = "$env:USERPROFILE\.eshkol",
    [switch]$NoPath,
    [switch]$DryRun
)

& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'
    if ($Version.Contains('..') -or $Version -cnotmatch '\Av[0-9][A-Za-z0-9._-]*\z') {
        throw "Invalid release tag: $Version"
    }
    if ([string]::IsNullOrWhiteSpace($Prefix)) { throw 'Supply an installation prefix.' }
    $cpu = $env:PROCESSOR_ARCHITEW6432
    if (!$cpu) { $cpu = $env:PROCESSOR_ARCHITECTURE }
    switch ($cpu) {
        'AMD64' { $arch = 'x64' }
        'ARM64' { $arch = 'arm64' }
        default { throw "Unsupported Windows architecture: $cpu" }
    }
    $flavor = $Variant.ToLowerInvariant()
    if ($arch -eq 'arm64' -and $flavor -eq 'cuda') {
        throw 'Windows ARM64 releases provide lite and xla.'
    }
    $name = "eshkol-$Version-windows-$arch-$flavor"
    $archive = "$name.zip"
    $base = "https://github.com/tsotchke/eshkol/releases/download/$Version"
    $target = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Prefix)
    Write-Output "Archive: $archive" "URL: $base/$archive" "Checksums: $base/SHA256SUMS.txt" "Prefix: $target"
    if ($DryRun) { return }
    if ($env:OS -ne 'Windows_NT') { throw 'This installer requires Windows.' }

    function Confirm-EshkolVersion([string]$Directory) {
        $runner = Join-Path $Directory 'bin\eshkol-run.exe'
        $stamp = Join-Path $Directory 'share\eshkol\release-tag'
        if ((Get-Content -LiteralPath $stamp -Raw).Trim() -cne $Version) {
            throw "Incorrect release tag in $stamp"
        }
        $reported = & $runner --version
        if ($LASTEXITCODE -ne 0 -or "$reported".Trim() -cne "Eshkol Compiler $Version") {
            throw "Could not verify $runner --version for $Version"
        }
    }

    [void][IO.Directory]::CreateDirectory($target)
    $stage = Join-Path $target ".staging-$PID"
    $lock = Join-Path $target '.eshkol-install-lock'
    $locked = $false
    [void](New-Item -ItemType Directory -Path $stage)
    try {
        $checksums = Join-Path $stage 'SHA256SUMS.txt'
        $zip = Join-Path $stage $archive
        $protocols = [Net.ServicePointManager]::SecurityProtocol
        try {
            if ($PSVersionTable.PSVersion.Major -eq 5) {
                [Net.ServicePointManager]::SecurityProtocol = $protocols -bor [Net.SecurityProtocolType]::Tls12
            }
            Invoke-WebRequest -UseBasicParsing -Uri "$base/SHA256SUMS.txt" -OutFile $checksums
            $pattern = '^[0-9a-fA-F]{64} [ *]' + [regex]::Escape($archive) + '$'
            $entries = @(Get-Content -LiteralPath $checksums | Where-Object { $_ -cmatch $pattern })
            if ($entries.Count -ne 1) { throw "Expected one SHA-256 entry for $archive" }
            Invoke-WebRequest -UseBasicParsing -Uri "$base/$archive" -OutFile $zip
        } finally {
            if ($PSVersionTable.PSVersion.Major -eq 5) {
                [Net.ServicePointManager]::SecurityProtocol = $protocols
            }
        }
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $entries[0].Substring(0, 64)) {
            throw "SHA-256 mismatch for $archive"
        }
        $unpacked = Join-Path $stage 'unpacked'
        Expand-Archive -LiteralPath $zip -DestinationPath $unpacked
        $sdk = Join-Path $unpacked $name
        Confirm-EshkolVersion $sdk

        [void](New-Item -ItemType Directory -Path $lock)
        $locked = $true
        $inventory = Join-Path $target '.eshkol-files'
        $backup = Join-Path $target ".previous-$([guid]::NewGuid())"
        $items = @(Get-ChildItem -LiteralPath $sdk -Force)
        $newInventory = Join-Path $stage 'files'
        $items.Name | Set-Content -LiteralPath $newInventory -Encoding UTF8
        $owned = @()
        if (Test-Path -LiteralPath $inventory) {
            $owned = @(Get-Content -LiteralPath $inventory -Encoding UTF8)
        }
        foreach ($item in $items) {
            $dest = Join-Path $target $item.Name
            if ((Test-Path -LiteralPath $dest) -and $owned -notcontains $item.Name) {
                throw "$dest already exists. Choose another -Prefix."
            }
        }
        $placed = @()
        $saved = @()
        try {
            if (Test-Path -LiteralPath $inventory) {
                [void](New-Item -ItemType Directory -Path $backup)
                Write-Output "Previous SDK: $backup"
                Move-Item -LiteralPath $inventory -Destination $backup
                $saved += '.eshkol-files'
            }
            foreach ($item in $items) {
                $dest = Join-Path $target $item.Name
                if (Test-Path -LiteralPath $dest) {
                    Move-Item -LiteralPath $dest -Destination $backup
                    $saved += $item.Name
                }
                Move-Item -LiteralPath $item.FullName -Destination $target
                $placed += $item.Name
            }
            Confirm-EshkolVersion $target
            Move-Item -LiteralPath $newInventory -Destination $inventory
        } catch {
            foreach ($entry in $placed) {
                Move-Item -LiteralPath (Join-Path $target $entry) -Destination $sdk
            }
            foreach ($entry in $saved) {
                Move-Item -LiteralPath (Join-Path $backup $entry) -Destination $target
            }
            throw
        }
    } finally {
        if ($locked) { [IO.Directory]::Delete($lock) }
        Remove-Item -LiteralPath $stage -Recurse -Force
    }

    $bin = Join-Path $target 'bin'
    if (!$NoPath) {
        $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
        if (($userPath -split ';') -notcontains $bin) {
            $newPath = if ($userPath) { "$bin;$userPath" } else { $bin }
            [Environment]::SetEnvironmentVariable('Path', $newPath, 'User')
        }
        if (($env:Path -split ';') -notcontains $bin) { $env:Path = "$bin;$env:Path" }
    }
    Write-Output "Installed and verified Eshkol Compiler $Version ($flavor)"
}
