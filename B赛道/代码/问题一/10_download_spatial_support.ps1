# Download the fixed 3x3 historical fields used only for Question 1 spatial sensitivity.
# Reruns keep existing raw files; choose a new output directory for a refreshed snapshot.
param(
    [string]$OutputDirectory = 'B赛道\外部数据\OpenMeteo_空间敏感性_问题一'
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$jobs = @(
    @{
        Name = 'era5_precip_025deg'
        Model = 'era5'
        Variable = 'precipitation'
        StartMonthDay = '08-09'
        Latitude = '28.0,28.0,28.0,28.25,28.25,28.25,28.5,28.5,28.5'
        Longitude = '85.25,85.5,85.75,85.25,85.5,85.75,85.25,85.5,85.75'
    },
    @{
        Name = 'era5land_t2m_01deg'
        Model = 'era5_land'
        Variable = 'temperature_2m'
        StartMonthDay = '08-05'
        Latitude = '28.2,28.2,28.2,28.3,28.3,28.3,28.4,28.4,28.4'
        Longitude = '85.4,85.5,85.6,85.4,85.5,85.6,85.4,85.5,85.6'
    }
)
$noElevation = 'nan,nan,nan,nan,nan,nan,nan,nan,nan'
$results = foreach ($job in $jobs) {
    foreach ($yr in 2021..2026) {
        $url = "https://archive-api.open-meteo.com/v1/archive?latitude=$($job.Latitude)&longitude=$($job.Longitude)&start_date=$yr-$($job.StartMonthDay)&end_date=$yr-09-10&hourly=$($job.Variable)&models=$($job.Model)&timezone=Asia%2FShanghai&cell_selection=nearest&elevation=$noElevation"
        $path = Join-Path $OutputDirectory ("$($job.Name)_$yr.json")
        if (-not (Test-Path -LiteralPath $path)) {
            Invoke-WebRequest -Uri $url -OutFile $path -TimeoutSec 60 -ErrorAction Stop
        }
        $file = Get-Item -LiteralPath $path
        [pscustomobject]@{
            Product = $job.Name
            Year = $yr
            Bytes = $file.Length
            SHA256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
            URL = $url
        }
    }
}
$results | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $OutputDirectory 'download_manifest.json') -Encoding utf8
$results | Select-Object Product,Year,Bytes,SHA256 | Format-Table -AutoSize
