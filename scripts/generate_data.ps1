param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

& (Join-Path $PSScriptRoot "python_with_numpy.ps1") "scripts\generate_data.py" @ScriptArgs
exit $LASTEXITCODE
