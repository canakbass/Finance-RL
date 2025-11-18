# Python 3.11 Otomatik Kurulum ve Çalıştırma Scripti

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Python 3.11 Sanal Ortam Kurulumu" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Python 3.11 kontrolü
Write-Host "Checking for Python 3.11..." -ForegroundColor Yellow

$python311Found = $false
$pythonCmd = ""

# py launcher dene
try {
    $version = py -3.11 --version 2>&1 | Out-String
    if ($version -match "Python 3.11") {
        $python311Found = $true
        $pythonCmd = "py -3.11"
        Write-Host "Python 3.11 found via py launcher" -ForegroundColor Green
    }
} catch {
    # Ignore
}

# Bulunamazsa uyar
if (-not $python311Found) {
    Write-Host ""
    Write-Host "Python 3.11 NOT FOUND!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Download Python 3.11.9:" -ForegroundColor Yellow
    Write-Host "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "During installation:" -ForegroundColor Yellow
    Write-Host "  - Check 'Add Python to PATH'" -ForegroundColor White
    Write-Host "  - Check 'Install for all users'" -ForegroundColor White
    Write-Host ""
    
    $response = Read-Host "Open download page? (y/n)"
    if ($response -eq "y") {
        Start-Process "https://www.python.org/downloads/release/python-3119/"
    }
    exit 1
}

# Check if venv exists
$venvPath = "venv311"

if (Test-Path $venvPath) {
    Write-Host ""
    Write-Host "Virtual environment already exists" -ForegroundColor Yellow
    $response = Read-Host "Recreate? (y/n)"
    
    if ($response -eq "y") {
        Write-Host "Removing old venv..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force $venvPath
    } else {
        Write-Host "Using existing venv" -ForegroundColor Green
        Write-Host ""
        Write-Host "To activate: .\venv311\Scripts\Activate.ps1" -ForegroundColor Cyan
        exit 0
    }
}

# Create venv
Write-Host ""
Write-Host "Creating virtual environment..." -ForegroundColor Yellow

Invoke-Expression "$pythonCmd -m venv venv311"

if ($LASTEXITCODE -eq 0) {
    Write-Host "Virtual environment created!" -ForegroundColor Green
} else {
    Write-Host "Failed to create venv" -ForegroundColor Red
    exit 1
}

# Activate and install
Write-Host ""
Write-Host "Installing dependencies..." -ForegroundColor Yellow
Write-Host "This may take a few minutes..." -ForegroundColor Yellow
Write-Host ""

# Run pip install in the venv
& ".\venv311\Scripts\python.exe" -m pip install --upgrade pip
& ".\venv311\Scripts\python.exe" -m pip install -r requirements.txt

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host "SETUP COMPLETE!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "To use the project:" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "1. Activate venv:" -ForegroundColor Yellow
    Write-Host "   .\venv311\Scripts\Activate.ps1" -ForegroundColor White
    Write-Host ""
    Write-Host "2. Train model:" -ForegroundColor Yellow
    Write-Host "   python main.py" -ForegroundColor White
    Write-Host ""
    Write-Host "3. Visualize:" -ForegroundColor Yellow
    Write-Host "   python visualize_results.py" -ForegroundColor White
    Write-Host ""
} else {
    Write-Host ""
    Write-Host "Error installing dependencies" -ForegroundColor Red
    Write-Host "Try manual install: pip install -r requirements.txt" -ForegroundColor Yellow
}
