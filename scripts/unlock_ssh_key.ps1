$ErrorActionPreference = 'Stop'
$studyRoot = Split-Path -Parent $PSScriptRoot
$resultPath = Join-Path $studyRoot 'infra\ssh_unlock_result.json'
$sshAddPath = Join-Path $env:WINDIR 'System32\OpenSSH\ssh-add.exe'
$primeKeyPath = Join-Path $env:USERPROFILE '.ssh\primeintellect_ed25519'
$primePublicPath = $primeKeyPath + '.pub'
$Host.UI.RawUI.WindowTitle = 'Prime SSH key unlock'

Write-Host 'Load the existing Prime Intellect SSH key.'
Get-Service -Name ssh-agent | Format-Table Name,Status,StartType
Write-Host ('Key file: ' + $primeKeyPath)
Write-Host ('Key file exists: ' + (Test-Path -LiteralPath $primeKeyPath))
Write-Host 'If OpenSSH asks for a passphrase, enter it here. It will not be displayed.'
& $sshAddPath $primeKeyPath
$loadExit = $LASTEXITCODE
& $sshAddPath -T $primePublicPath
$signExit = $LASTEXITCODE
@{
    timestamp = (Get-Date).ToUniversalTime().ToString('o')
    load_exit_code = $loadExit
    signing_exit_code = $signExit
    signing_works = ($signExit -eq 0)
} | ConvertTo-Json | Set-Content -LiteralPath $resultPath -Encoding UTF8
if ($signExit -eq 0) {
    Write-Host 'Success: the agent can sign with this key. You can return to the chat.' -ForegroundColor Green
} else {
    Write-Host 'The key is not unlocked yet. Return to the chat with the error message, without including a passphrase.' -ForegroundColor Yellow
}
Read-Host 'Press Enter to close this window'
