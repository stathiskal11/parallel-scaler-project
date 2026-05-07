param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

& (Join-Path $PSScriptRoot "python_with_numpy.ps1") "scripts\verify_scaler.py" @ScriptArgs
exit $LASTEXITCODE
