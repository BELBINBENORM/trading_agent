while ($true) {
    python run_shadow.py --source mt5 --live
    Write-Host "stopped, restarting in 30s (Ctrl-C twice to quit)"
    Start-Sleep -Seconds 30
}