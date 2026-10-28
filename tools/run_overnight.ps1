# Runs modelling scripts one after another (never two heavy runs in parallel) and logs to a folder OUTSIDE the repo.
# Usage (repo root, environment active):  powershell -ExecutionPolicy Bypass -File tools\run_overnight.ps1 -Plan night1
# A step that crashes (out of memory etc.) is restarted once and resumes from its checkpoints.
# The first step of each plan must succeed; later steps continue even if one fails (each writes its own results file).
param([ValidateSet("night1", "night2")][string]$Plan = "night1")

$plans = @{
    "night1" = @(
        "scripts/11_baselines.py --overwrite",
        "scripts/11_baselines.py --sensitivity S8",
        "scripts/11_baselines.py --sensitivity S4",
        "scripts/11_baselines.py --sensitivity S1",
        "scripts/11_baselines.py --sensitivity S3"
    )
    "night2" = @(
        "scripts/12_gbm.py --variant structured --overwrite",
        "scripts/12_gbm.py --variant structured --sensitivity S3",
        "scripts/12_gbm.py --variant text --overwrite"
    )
}

$logDir = Join-Path (Split-Path (Get-Location) -Parent) "run_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir ("{0}_{1}.log" -f $Plan, (Get-Date -Format "yyyy-MM-dd_HHmm"))
$first = $true
foreach ($step in $plans[$Plan]) {
    $start = Get-Date
    "=== $start  START  python $step" | Tee-Object -FilePath $log -Append
    for ($attempt = 1; $attempt -le 2; $attempt++) {      # a crashed step is retried once; checkpoints let it resume
        python -u $step.Split(" ") 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
        $code = $LASTEXITCODE
        if ($code -eq 0 -or $code -eq 1) { break }        # 0 = done, 1 = a check failed (retrying would not help)
        "=== $(Get-Date)  step crashed (exit $code), attempt $attempt; resuming from checkpoints" | Tee-Object -FilePath $log -Append
    }
    "=== $(Get-Date)  END (exit $code, {0:N1} h)  python $step" -f ((Get-Date) - $start).TotalHours | Tee-Object -FilePath $log -Append
    if ($first -and $code -ne 0) { "=== first step failed: plan stopped" | Tee-Object -FilePath $log -Append; break }
    $first = $false
}
"=== plan $Plan finished; log: $log" | Tee-Object -FilePath $log -Append
