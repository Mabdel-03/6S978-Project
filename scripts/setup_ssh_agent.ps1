$ErrorActionPreference = 'Stop'
$studyRoot = Split-Path -Parent $PSScriptRoot
$resultPath = Join-Path $studyRoot 'infra\ssh_agent_setup.json'
try {
    Set-Service -Name ssh-agent -StartupType Automatic
    Start-Service -Name ssh-agent
    Get-Service -Name ssh-agent |
        Select-Object Name, @{Name='Status';Expression={$_.Status.ToString()}}, @{Name='StartType';Expression={$_.StartType.ToString()}} |
        ConvertTo-Json |
        Set-Content -LiteralPath $resultPath -Encoding UTF8
    exit 0
} catch {
    @{Error=$_.Exception.Message} | ConvertTo-Json | Set-Content -LiteralPath $resultPath -Encoding UTF8
    exit 1
}
