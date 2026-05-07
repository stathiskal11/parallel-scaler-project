param(
    [Parameter(Mandatory = $true)]
    [string]$Binary,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ProgramArgs
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$MsysRoot = "C:\msys64"
$env:PATH = "$MsysRoot\mingw64\bin;$MsysRoot\usr\bin;$env:PATH"

$BinaryPath = $Binary
if (!(Test-Path $BinaryPath)) {
    $BinaryPath = Join-Path $ProjectRoot $Binary
}
if (!(Test-Path $BinaryPath)) {
    throw "Executable not found: $Binary"
}
$BinaryPath = (Resolve-Path $BinaryPath).Path

& $BinaryPath @ProgramArgs
exit $LASTEXITCODE
