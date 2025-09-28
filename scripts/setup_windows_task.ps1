# PowerShell script to setup Windows Task Scheduler for daily data refresh
# Run as Administrator

$TaskName = "StockPredictor Daily Refresh"
$ScriptPath = "C:\StockPredictor\daily_data_refresh.py"
$PythonPath = "python"

# Create the task action
$Action = New-ScheduledTaskAction -Execute $PythonPath -Argument $ScriptPath -WorkingDirectory "C:\StockPredictor"

# Create the task trigger (daily at 5:30 PM)
$Trigger = New-ScheduledTaskTrigger -Daily -At "17:30"

# Create task settings
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable

# Create the task
Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "Daily data refresh for StockPredictor after market close"

Write-Host "Task '$TaskName' created successfully!"
Write-Host "The task will run daily at 5:30 PM to refresh stock data and retrain models."
