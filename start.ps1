$env:TRUSTVAULT_SECRET_KEY = [Environment]::GetEnvironmentVariable("TRUSTVAULT_SECRET_KEY", "User")
$env:TRUSTVAULT_ADMIN_USERNAME = [Environment]::GetEnvironmentVariable("TRUSTVAULT_ADMIN_USERNAME", "User")
$env:TRUSTVAULT_ADMIN_PASSWORD_HASH = [Environment]::GetEnvironmentVariable("TRUSTVAULT_ADMIN_PASSWORD_HASH", "User")

if (-not $env:TRUSTVAULT_SECRET_KEY -or -not $env:TRUSTVAULT_ADMIN_USERNAME -or -not $env:TRUSTVAULT_ADMIN_PASSWORD_HASH) {
    Write-Host "TRUSTVAULT credentials are missing!" -ForegroundColor Red
    exit 1
}

python app.py
