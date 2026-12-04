param([string]$Archive = "", [string]$Wheelhouse = "")
$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot 'runtime/python/python.exe'
Push-Location $projectRoot
try {
    $installPython = @'
import sys
from pathlib import Path
from app.portable.developer_python import install

archive = sys.argv[1] if len(sys.argv) > 1 else None
print(install(Path.cwd(), archive=archive or None))
'@
    & $python -B -c $installPython $Archive
    if ($LASTEXITCODE -ne 0) { throw 'Development Python packaging failed.' }
    $bootstrap = Join-Path $projectRoot 'runtime/development-tools/virtualenv'
    if (-not (Test-Path -LiteralPath $bootstrap)) {
        $stage = "$bootstrap-$([guid]::NewGuid()).partial"
        $sources = @('--index-url', 'https://pypi.org/simple')
        if ($Wheelhouse) { $sources = @('--no-index', '--find-links', $Wheelhouse) }
        $oldConfig = $env:PIP_CONFIG_FILE
        $oldRequire = $env:PIP_REQUIRE_VIRTUALENV
        try {
            $env:PIP_CONFIG_FILE = 'NUL'
            $env:PIP_REQUIRE_VIRTUALENV = '0'
            & $python -B -m pip --isolated install --disable-pip-version-check --no-cache-dir --no-deps --only-binary=:all: --require-hashes @sources --target $stage -r packaging/virtualenv.lock
            if ($LASTEXITCODE -ne 0) { throw "Virtualenv bootstrap provisioning failed. Inspect staging at $stage." }
            [System.IO.Directory]::Move($stage, $bootstrap)
        } finally {
            $env:PIP_CONFIG_FILE = $oldConfig
            $env:PIP_REQUIRE_VIRTUALENV = $oldRequire
        }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $bootstrap 'virtualenv/__main__.py') -PathType Leaf)) {
        throw "Existing virtualenv bootstrap is incomplete. It was preserved."
    }
} finally { Pop-Location }
