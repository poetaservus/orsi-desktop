[CmdletBinding(DefaultParameterSetName = "Build")]
param(
    [ValidateSet("auto", "cloud", "cpu", "cuda")]
    [string]$Backend = "auto",
    [Parameter(ParameterSetName = "Launch", Mandatory = $true)]
    [switch]$Launch,
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$runtimeRoot = Join-Path $projectRoot "runtime"
$bootstrapRoot = Join-Path $runtimeRoot ".bootstrap"
$pythonRoot = Join-Path $runtimeRoot "python"
$logPath = Join-Path $bootstrapRoot "install.log"
$verifier = Join-Path $PSScriptRoot "verify-public-runtime.py"

# Astral release 20261124, asset digest from the upstream GitHub release API.
$pythonUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/20261124/cpython-3.12.16%2B20261124-x86_64-pc-windows-msvc-install_only.tar.gz"
$pythonSha256 = "8152ff5b6c6c044ddbbaa3531dda59cb9ce5bd6cb670d4c9ac2e3ab91afa8778"
$coreFiles = @("python.exe", "pythonw.exe", "python312.dll", "python3.dll",
    "vcruntime140.dll", "vcruntime140_1.dll", "python312._pth", ".orsi-inventory.json")
$pipOptions = @("--disable-pip-version-check", "--no-cache-dir", "--no-input",
    "--keyring-provider", "disabled", "--index-url", "https://pypi.org/simple",
    "--retries", "3", "--timeout", "30", "--progress-bar", "off")
$stagingNamePattern = '^(?:w-[a-z0-9]{8}\.[a-z0-9]{3}|work-[a-f0-9]{32})$'

function Assert-PlainPath([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
    if ($item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "O.R.S.I. setup requires ordinary local directories and files. Found a link at $Path."
    }
}

function Write-InstallLog([string]$Message) {
    # Diagnostic URLs can contain proxy credentials, signed query strings or tokens.
    $safe = ($Message -replace '(?i)https?://[^\s''"<>]+', '[network URL omitted]').Replace($projectRoot, '[O.R.S.I. folder]')
    [IO.File]::AppendAllText($logPath, "[$([DateTimeOffset]::Now.ToString('o'))] $safe" + [Environment]::NewLine)
}

function Write-Step([string]$Message) {
    if ($Quiet) { [Console]::Error.WriteLine($Message) } else { Write-Host $Message }
    Write-InstallLog $Message
}

function Invoke-Native([string]$Program, [string[]]$Arguments, [string]$Operation) {
    # Windows PowerShell 5.1 can turn native stderr into PowerShell error records.
    # Capture it in the log and trust the native exit code.
    $ErrorActionPreference = "Continue"
    $previousEncoding = [Console]::OutputEncoding
    try {
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
        & $Program @Arguments 2>&1 | ForEach-Object { Write-InstallLog ([string]$_) }
        $code = $LASTEXITCODE
    } finally { [Console]::OutputEncoding = $previousEncoding }
    if ($code -ne 0) { throw "$Operation failed with exit code $code." }
}

function Invoke-Pip([string]$Python, [string[]]$Arguments, [string]$Operation) {
    Invoke-Native $Python (@("-I", "-B", "-X", "utf8", "-m", "pip", "--isolated") + $Arguments) $Operation
}

function Get-Sha256([string]$Path) {
    Assert-PlainPath $Path
    $stream = [IO.File]::OpenRead($Path)
    try {
        $algorithm = [Security.Cryptography.SHA256]::Create()
        try {
            return [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace("-", "").ToLowerInvariant()
        } finally { $algorithm.Dispose() }
    } finally { $stream.Dispose() }
}

function Get-Fingerprint([string]$Flavor) {
    $paths = @("packaging/public-runtime.lock", "packaging/public-browser.lock.json", "packaging/public-git.lock.json", "packaging/langid-build.lock",
        "packaging/langid-source.lock", "requirements-voice.lock")
    if ($Flavor -ne "cloud") {
        $paths += @("requirements-inference-$Flavor.txt", "packaging/build-llama-server.ps1")
    }
    # Bump the layout revision when a compatible dependency set needs a fresh install.
    return (@("v1", $Flavor, $pythonSha256) + @($paths | ForEach-Object {
        Get-Sha256 (Join-Path $projectRoot $_)
    })) -join ":"
}

function Read-Marker {
    $path = Join-Path $pythonRoot ".orsi-ready.json"
    try {
        Assert-PlainPath $path
        if ([IO.File]::Exists($path) -and ([IO.FileInfo]::new($path)).Length -lt 16384) {
            return [IO.File]::ReadAllText($path) | ConvertFrom-Json
        }
    } catch { Write-InstallLog "The existing completion marker could not be read." }
    return $null
}

function Assert-StartupHooks {
    # An explicit "import site" in python312._pth takes precedence over -S.
    # Check the package startup hooks before allowing the local interpreter to run.
    $library = Join-Path $pythonRoot "Lib"
    $packages = Join-Path $library "site-packages"
    foreach ($directory in @($pythonRoot, $library, $packages, (Join-Path $pythonRoot "DLLs"))) {
        Assert-PlainPath $directory
        foreach ($name in @("sitecustomize.py", "sitecustomize.pyc", "sitecustomize")) {
            if (Test-Path -LiteralPath (Join-Path $directory $name)) {
                throw "Unexpected interpreter startup customization."
            }
        }
    }
    $inventory = [IO.File]::ReadAllText((Join-Path $pythonRoot ".orsi-inventory.json"))
    foreach ($path in [IO.Directory]::EnumerateFiles($packages, "*.pth")) {
        $key = [regex]::Escape('"Lib/site-packages/' + [IO.Path]::GetFileName($path) + '":[')
        $entry = [regex]::Match($inventory, $key + '[0-9]+,[0-9]+,"([a-f0-9]{64})"\]')
        if (-not $entry.Success -or (Get-Sha256 $path) -cne $entry.Groups[1].Value) {
            throw "An installed Python startup hook is unrecognized or has changed."
        }
    }
}

function Test-Runtime($Marker, [string]$Fingerprint) {
    if ($null -eq $Marker -or $Marker.fingerprint -cne $Fingerprint) { return $false }
    try {
        foreach ($name in $coreFiles) {
            if ((Get-Sha256 (Join-Path $pythonRoot $name)) -cne $Marker.files.$name) {
                throw "Changed runtime file $name."
            }
        }
        Assert-StartupHooks
        Invoke-Native (Join-Path $pythonRoot "python.exe") @("-I", "-B", "-X", "utf8", "-S", $verifier, "check", $pythonRoot) "Runtime integrity check"
        if ($Marker.backend -ne "cloud") {
            Assert-PlainPath (Join-Path $runtimeRoot "llama-server")
            if ((Get-Sha256 (Join-Path $runtimeRoot "llama-server/llama-server.exe")) -cne $Marker.server) {
                throw "Changed local inference server executable."
            }
        }
        return $true
    } catch {
        Write-InstallLog $_.Exception.Message
        return $false
    }
}

function Enter-InstallLock {
    $path = Join-Path $bootstrapRoot "install.lock"
    Assert-PlainPath $path
    $clock = [Diagnostics.Stopwatch]::StartNew()
    do {
        try {
            return [IO.File]::Open($path, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
        } catch [IO.IOException] {
            # ERROR_SHARING_VIOLATION or ERROR_LOCK_VIOLATION. Other I/O errors should fail now.
            if (($_.Exception.HResult -band 0xffff) -notin @(32, 33)) { throw }
            if ($clock.ElapsedMilliseconds -lt 600) {
                $message = "Another O.R.S.I. setup is running. Waiting for it to finish..."
                if ($Quiet) { [Console]::Error.WriteLine($message) } else { Write-Host $message }
            }
            Start-Sleep -Milliseconds 600
        }
    } while ($clock.Elapsed.TotalMinutes -lt 15)
    throw "Another setup is still running. Let it finish, then open ORSI.cmd again."
}

function Remove-Staging([string]$Path) {
    $fullPath = [IO.Path]::GetFullPath($Path)
    if ([IO.Path]::GetDirectoryName($fullPath) -ne $bootstrapRoot -or
        [IO.Path]::GetFileName($fullPath) -cnotmatch $stagingNamePattern) {
        throw "Unsafe bootstrap cleanup target."
    }
    Assert-PlainPath $bootstrapRoot
    Assert-PlainPath $fullPath
    if ([IO.Directory]::Exists($fullPath)) { [IO.Directory]::Delete($fullPath, $true) }
}

function Install-InspectionBrowser([string]$Work, [string]$Curl, [string]$Tar) {
    $lock = Join-Path $PSScriptRoot "public-browser.lock.json"
    $artifacts = [IO.File]::ReadAllText($lock) | ConvertFrom-Json
    Push-Location -LiteralPath $Work
    try {
        foreach ($artifact in $artifacts) {
            if ($artifact.directory -cnotmatch '^(chromium_headless_shell|ffmpeg|winldd)-[0-9]{1,8}$' -or
                $artifact.url -cnotmatch '^https://cdn\.playwright\.dev/' -or $artifact.sha256 -cnotmatch '^[a-f0-9]{64}$') {
                throw "The browser download pins are invalid. Use an official O.R.S.I. source checkout."
            }
            $archive = "$($artifact.directory).zip"
            $destination = "python/playwright-browsers/$($artifact.directory)"
            [IO.Directory]::CreateDirectory((Join-Path $Work $destination)) | Out-Null
            Invoke-Native $Curl @("-q", "--fail", "--silent", "--show-error", "--location",
                "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "15",
                "--max-time", "180", "--retry", "2", "--output", $archive, $artifact.url) "Browser download"
            if ((Get-Sha256 (Join-Path $Work $archive)) -cne $artifact.sha256) {
                throw "Browser archive SHA-256 mismatch for $($artifact.directory)."
            }
            Invoke-Native $Tar @("-xf", $archive, "-C", $destination) "Browser extraction"
        }
    } finally { Pop-Location }
}

function Install-PortableGit([string]$Work, [string]$Curl, [string]$Tar) {
    $pin = [IO.File]::ReadAllText((Join-Path $PSScriptRoot "public-git.lock.json")) | ConvertFrom-Json
    if ($pin.url -cnotmatch '^https://github\.com/git-for-windows/git/releases/download/v[^/]+/MinGit-[0-9.]+-64-bit\.zip$' -or
        $pin.sha256 -cnotmatch '^[a-f0-9]{64}$') {
        throw "The MinGit download pin is invalid. Use an official O.R.S.I. source checkout."
    }
    [IO.Directory]::CreateDirectory((Join-Path $Work "python/git")) | Out-Null
    Push-Location -LiteralPath $Work
    try {
        Invoke-Native $Curl @("-q", "--fail", "--silent", "--show-error", "--location",
            "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "15",
            "--max-time", "180", "--retry", "2", "--output", "mingit.zip", $pin.url) "MinGit download"
        if ((Get-Sha256 (Join-Path $Work "mingit.zip")) -cne $pin.sha256) {
            throw "MinGit archive SHA-256 mismatch."
        }
        Invoke-Native $Tar @("-xf", "mingit.zip", "-C", "python/git") "MinGit extraction"
    } finally { Pop-Location }
}

function Install-Runtime([string]$Flavor, [string]$Fingerprint) {
    $system = [Environment]::SystemDirectory
    $curl = Join-Path $system "curl.exe"
    $tar = Join-Path $system "tar.exe"
    if (-not [IO.File]::Exists($curl) -or -not [IO.File]::Exists($tar)) {
        throw "Windows curl.exe or tar.exe is missing. Use a current Windows 11 x64 installation."
    }
    $drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($runtimeRoot))
    $minimum = if ($Flavor -eq "cuda") { 8GB } else { 2GB }
    if ($drive.AvailableFreeSpace -lt $minimum) {
        throw "Free at least $([int]($minimum / 1GB)) GB on the drive containing O.R.S.I., then retry."
    }

    # Keep wheel paths below legacy Windows path limits in nested source folders.
    $work = Join-Path $bootstrapRoot ("w-" + [IO.Path]::GetRandomFileName())
    if (Get-Item -LiteralPath $work -Force -ErrorAction SilentlyContinue) {
        throw "The temporary setup folder already exists. Open ORSI.cmd to retry."
    }
    $stage = Join-Path $work "python"
    $python = Join-Path $stage "python.exe"
    $archive = Join-Path $work "python.tar.gz"
    $voiceLock = Join-Path $projectRoot "requirements-voice.lock"
    $voiceWheel = Join-Path $work "vosk-0.3.45-py3-none-win_amd64.whl"
    $serverRoot = Join-Path $runtimeRoot "llama-server"
    $oldPython = Join-Path $work "previous-python"
    $oldServer = Join-Path $work "previous-server"
    $originalPath = $env:PATH
    $originalTemp = $env:TEMP
    $originalTmp = $env:TMP
    $originalPipConfig = $env:PIP_CONFIG_FILE
    $runtimeReady = $false

    try {
        [IO.Directory]::CreateDirectory((Join-Path $work "tmp")) | Out-Null
        $env:TEMP = Join-Path $work "tmp"
        $env:TMP = $env:TEMP
        $env:PIP_CONFIG_FILE = "NUL"
        $env:PATH = "$system;$env:SystemRoot"

        Write-Step "Acquiring Python 3.12 for Windows x64..."
        Invoke-Native $curl @("-q", "--fail", "--silent", "--show-error", "--location",
            "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "15",
            "--max-time", "180", "--retry", "2", "--output", $archive, $pythonUrl) "Python download"
        if ((Get-Sha256 $archive) -cne $pythonSha256) {
            throw "Python archive SHA-256 mismatch. Retry from an official O.R.S.I. source checkout."
        }
        # Windows bsdtar builds can decode argv using a legacy code page.
        # Set the Unicode working directory in PowerShell and pass ASCII names.
        Push-Location -LiteralPath $work
        try {
            Invoke-Native $tar @("-xf", "python.tar.gz") "Python extraction"
        } finally { Pop-Location }
        Assert-PlainPath $stage
        foreach ($name in @("python.exe", "python312.dll", "Lib/os.py", "DLLs/_ssl.pyd")) {
            if (-not [IO.File]::Exists((Join-Path $stage $name))) {
                throw "Python extraction did not produce $name."
            }
        }

        $paths = @("Lib", "DLLs", "Lib\site-packages")
        $pathFile = Join-Path $stage "python312._pth"
        [IO.File]::WriteAllLines($pathFile, ($paths + "import site"), [Text.Encoding]::ASCII)

        Write-Step "Installing pinned dependencies..."
        $installOptions = @("install", "--no-compile", "--no-deps", "--require-hashes", "--no-warn-script-location") + $pipOptions
        Invoke-Pip $python ($installOptions + @("--only-binary=:all:", "-r", (Join-Path $PSScriptRoot "public-runtime.lock"))) "Desktop dependency installation"
        Invoke-Pip $python ($installOptions + @("--only-binary=:all:", "-r", (Join-Path $PSScriptRoot "langid-build.lock"))) "Language detector build-tool installation"
        # This single pinned package ships as pure Python source. Build only
        # after pip has verified its hash, with the already verified build tools.
        Invoke-Pip $python ($installOptions + @("--no-build-isolation", "--no-binary=:all:", "-r", (Join-Path $PSScriptRoot "langid-source.lock"))) "Language detector installation"
        Invoke-Pip $python (@("download", "--no-deps", "--require-hashes", "--only-binary=:all:", "--dest", $work, "-r", $voiceLock) + $pipOptions) "Vosk wheel download"

        Write-Step "Preparing the preview browser..."
        Install-InspectionBrowser $work $curl $tar
        Write-Step "Preparing portable Git..."
        Install-PortableGit $work $curl $tar

        $serverHash = $null
        if ($Flavor -ne "cloud") {
            $inferenceRequirements = Join-Path $projectRoot "requirements-inference-$Flavor.txt"
            Invoke-Pip $python (@("install", "--no-compile", "--only-binary=:all:", "-r", $inferenceRequirements) + $pipOptions) "Optional local inference dependency installation"
            & (Join-Path $PSScriptRoot "build-llama-server.ps1") -Backend $Flavor -RuntimeRoot $work |
                ForEach-Object { Write-InstallLog ([string]$_) }
            $serverHash = Get-Sha256 (Join-Path $work "llama-server/llama-server.exe")
        }

        Write-Step "Verifying the environment..."
        Invoke-Pip $python @("check") "Dependency consistency check"
        Invoke-Native $python @("-I", "-B", "-X", "utf8", $verifier, "verify", $stage, "--root", $projectRoot,
            "--voice-wheel", $voiceWheel, "--backend", $Flavor) "Desktop runtime verification"

        # The source root is relative to the final runtime, even after relocation.
        [IO.File]::WriteAllLines($pathFile, ($paths + @("..\..", "import site")), [Text.Encoding]::ASCII)
        Invoke-Native $python @("-I", "-B", "-X", "utf8", "-S", $verifier, "seal", $stage) "Runtime inventory"
        $hashes = @{}
        foreach ($name in $coreFiles) { $hashes[$name] = Get-Sha256 (Join-Path $stage $name) }
        $record = @{ fingerprint = $Fingerprint; backend = $Flavor; files = $hashes; server = $serverHash }

        # Keep the previous runtime in rollback storage until Chromium starts from
        # its installed path. The deeper staging path can exceed Windows' launch limit.
        $candidatePlaced = $false
        try {
            if ($Flavor -ne "cloud") {
                Assert-PlainPath $serverRoot
                if ([IO.Directory]::Exists($serverRoot)) { [IO.Directory]::Move($serverRoot, $oldServer) }
                [IO.Directory]::Move((Join-Path $work "llama-server"), $serverRoot)
            }
            if ([IO.Directory]::Exists($pythonRoot)) { [IO.Directory]::Move($pythonRoot, $oldPython) }
            [IO.Directory]::Move($stage, $pythonRoot)
            $candidatePlaced = $true
            Write-Step "Verifying the preview browser..."
            $env:TEMP = $originalTemp
            $env:TMP = $originalTmp
            $installedPython = Join-Path $pythonRoot "python.exe"
            Invoke-Native $installedPython @("-I", "-B", "-X", "utf8", $verifier, "browser", $pythonRoot,
                "--root", $projectRoot) "Preview browser verification"
            [IO.File]::WriteAllText((Join-Path $pythonRoot ".orsi-ready.json"), ($record | ConvertTo-Json -Compress))
            $runtimeReady = $true
        } catch {
            if ($candidatePlaced) { [IO.Directory]::Move($pythonRoot, $stage) }
            if ([IO.Directory]::Exists($oldPython) -and -not [IO.Directory]::Exists($pythonRoot)) {
                [IO.Directory]::Move($oldPython, $pythonRoot)
            }
            if ($Flavor -ne "cloud" -and -not [IO.Directory]::Exists((Join-Path $work "llama-server")) -and
                [IO.Directory]::Exists($serverRoot)) {
                [IO.Directory]::Move($serverRoot, (Join-Path $work "llama-server"))
            }
            if ([IO.Directory]::Exists($oldServer)) { [IO.Directory]::Move($oldServer, $serverRoot) }
            throw "Publishing the runtime failed. Close the O.R.S.I. window from this folder, then retry. $($_.Exception.Message)"
        }
    } finally {
        $env:PATH = $originalPath
        $env:TEMP = $originalTemp
        $env:TMP = $originalTmp
        $env:PIP_CONFIG_FILE = $originalPipConfig
        try {
            # If rollback itself failed, keep the previous Python available for recovery.
            if ($runtimeReady -or (-not [IO.Directory]::Exists($oldPython) -and -not [IO.Directory]::Exists($oldServer))) {
                Remove-Staging $work
            }
        } catch { Write-InstallLog "Could not remove local staging files. $($_.Exception.Message)" }
    }
}

$lock = $null
$originalProgress = $ProgressPreference
$ProgressPreference = "SilentlyContinue"
$pushed = $false
try {
    if (-not [Environment]::Is64BitProcess -or $env:PROCESSOR_ARCHITECTURE -ne "AMD64" -or
        $env:PROCESSOR_ARCHITEW6432 -eq "ARM64") {
        throw "This release requires 64-bit Windows on an x64 processor."
    }
    if (-not [IO.File]::Exists((Join-Path $projectRoot "app/main.py"))) {
        throw "O.R.S.I. source files are missing. Extract the complete source ZIP into a writable folder."
    }
    foreach ($directory in @($projectRoot, $runtimeRoot, $bootstrapRoot, $pythonRoot)) {
        Assert-PlainPath $directory
    }
    [IO.Directory]::CreateDirectory($bootstrapRoot) | Out-Null
    $lock = Enter-InstallLock
    Assert-PlainPath $logPath
    Push-Location -LiteralPath $projectRoot
    $pushed = $true

    $marker = Read-Marker
    if ($Backend -eq "auto") {
        $Backend = if ($marker.backend -in @("cpu", "cuda")) { $marker.backend } else { "cloud" }
    }
    $fingerprint = Get-Fingerprint $Backend
    if (-not (Test-Runtime $marker $fingerprint)) {
        Write-Step "Preparing O.R.S.I..."
        # Interrupted runs have a unique directory. A later run can work even if
        # a child process still holds a file from the previous attempt.
        foreach ($item in (Get-ChildItem -LiteralPath $bootstrapRoot -Filter "w*-*" -Directory -Force)) {
            if ($item.Name -cmatch $stagingNamePattern -and
                $item.LastWriteTimeUtc -lt [DateTime]::UtcNow.AddDays(-1) -and
                -not [IO.Directory]::Exists((Join-Path $item.FullName "previous-python")) -and
                -not [IO.Directory]::Exists((Join-Path $item.FullName "previous-server"))) {
                try { Remove-Staging $item.FullName } catch { Write-InstallLog "Could not remove an abandoned setup directory." }
            }
        }
        Install-Runtime $Backend $fingerprint
        Write-InstallLog "Published the verified application-local runtime."
    } else {
        Write-InstallLog "Using the verified application-local runtime."
    }

    foreach ($name in @("state", "models", "config")) {
        $directory = Join-Path $projectRoot $name
        Assert-PlainPath $directory
        [IO.Directory]::CreateDirectory($directory) | Out-Null
    }
    if ($Launch) {
        Write-Step "Starting O.R.S.I..."
        $env:PATH = "$(Join-Path $pythonRoot 'Lib/site-packages/nvidia/cu13/bin/x86_64');$env:PATH"
        $process = Start-Process -FilePath (Join-Path $pythonRoot "pythonw.exe") -ArgumentList "-I", "-B", "-m", "app.main" -WorkingDirectory $projectRoot -PassThru
        $startupClock = [Diagnostics.Stopwatch]::StartNew()
        do {
            if ($process.WaitForExit(250)) { break }
            $process.Refresh()
        } while ($process.MainWindowHandle -eq [IntPtr]::Zero -and $startupClock.Elapsed.TotalSeconds -lt 30)
        if ($process.HasExited -and $process.ExitCode -ne 0) {
            throw "The O.R.S.I. desktop process exited with code $($process.ExitCode)."
        }
    } elseif (-not $Quiet) {
        Write-Host "O.R.S.I. runtime is ready."
    }
} catch {
    $message = $_.Exception.Message -replace '(?i)https?://[^\s''"<>]+', '[network URL omitted]'
    if ($null -ne $lock) {
        try { Assert-PlainPath $logPath; Write-InstallLog $message } catch {}
    }
    [Console]::Error.WriteLine("O.R.S.I. setup failed. $message")
    [Console]::Error.WriteLine("Check the connection and available disk space, then open ORSI.cmd again. Setup log: $logPath")
    exit 1
} finally {
    if ($pushed) { Pop-Location }
    if ($null -ne $lock) { $lock.Dispose() }
    $ProgressPreference = $originalProgress
}
