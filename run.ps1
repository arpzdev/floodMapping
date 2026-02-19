$ErrorActionPreference = "Stop"

Write-Host "=== Balkumari Flood Simulation Started ==="

Write-Host "Step 1: Fetching rainfall data"
python .\src\fetch_rain.py .\config.json

Write-Host "Step 2: Preprocessing DEM"
python .\src\preprocess_dem.py .\config.json

Write-Host "Step 3: Running flood simulation"
python .\src\simulate.py .\config.json

Write-Host "Step 4: Creating flood animation"
python .\src\animate.py .\config.json

Write-Host "=== DONE. Check outputs folder ==="
