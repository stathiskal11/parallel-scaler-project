param(
    [string]$MsysRoot = "C:\msys64",
    [string]$MpiExec = "C:\Program Files\MATLAB\MATLAB Runtime\R2024a\bin\win64\msmpi\mpiexec.exe"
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

    throw "Could not find a Python executable with NumPy. Install NumPy or run with the Python from C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe."
}

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Bash = Join-Path $MsysRoot "usr\bin\bash.exe"
$Python = Get-PythonWithNumpy

if (!(Test-Path $Bash)) {
    throw "MSYS2 bash not found at $Bash"
}

$ProjectUnix = $ProjectRoot -replace "\\", "/"
if ($ProjectUnix -match "^([A-Za-z]):/(.*)$") {
    $ProjectUnix = "/" + $Matches[1].ToLowerInvariant() + "/" + $Matches[2]
}

$env:PATH = "$MsysRoot\mingw64\bin;$MsysRoot\usr\bin;$env:PATH"

& $Bash -lc "export PATH=/mingw64/bin:/usr/bin:`$PATH; cd '$ProjectUnix'; make -j2; make mpi"
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if (Test-Path $MpiExec) {
    & $Python (Join-Path $ProjectRoot "scripts\run_correctness_suite.py") `
        --msys-root $MsysRoot `
        --mpiexec $MpiExec
} else {
    & $Python (Join-Path $ProjectRoot "scripts\run_correctness_suite.py") `
        --msys-root $MsysRoot `
        --skip-mpi
    Write-Warning "MPI launcher not found at $MpiExec; MPI was compiled but not correctness-tested."
}
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
