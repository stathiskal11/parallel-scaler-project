param(
    [Parameter(Mandatory = $true)]
    [string]$Script,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

$ErrorActionPreference = "Stop"

function Get-PythonWithNumpy {
    $candidates = @()

    $userPython = Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"
    if (Test-Path $userPython) {
        $candidates += $userPython
    }

    $commandPython = Get-Command python -ErrorAction SilentlyContinue
    if ($commandPython) {
        $candidates += $commandPython.Source
    }

    $bundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
    if (Test-Path $bundledPython) {
        $candidates += $bundledPython
    }

    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        & $candidate -c "import numpy" 2>$null
        if ($LASTEXITCODE -eq 0) {
            return $candidate
        }
    }

    throw "Could not find Python with NumPy."
}

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ScriptPath = Join-Path $ProjectRoot $Script
if (!(Test-Path $ScriptPath)) {
    throw "Script not found: $ScriptPath"
}

$Python = Get-PythonWithNumpy
& $Python $ScriptPath @ScriptArgs
exit $LASTEXITCODE
