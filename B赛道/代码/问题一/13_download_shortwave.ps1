# Question 1: archive fixed ERA5 shortwave fields for the preregistered 3x3 support.
param([string]$OutputDirectory = 'B赛道\外部数据\OpenMeteo_辐射_问题一')
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$lat = '28.0,28.0,28.0,28.25,28.25,28.25,28.5,28.5,28.5'
$lon = '85.25,85.5,85.75,85.25,85.5,85.75,85.25,85.5,85.75'
$elev = 'nan,nan,nan,nan,nan,nan,nan,nan,nan'
$results = foreach ($yr in 2021..2026) {
    $url = "https://archive-api.open-meteo.com/v1/archive?latitude=$lat&longitude=$lon&start_date=$yr-08-09&end_date=$yr-09-10&hourly=shortwave_radiation&models=era5&timezone=Asia%2FShanghai&cell_selection=nearest&elevation=$elev"
    $path = Join-Path $OutputDirectory "era5_shortwave_025deg_$yr.json"
    if (-not (Test-Path -LiteralPath $path)) {
        Invoke-WebRequest -Uri $url -OutFile $path -TimeoutSec 90 -ErrorAction Stop
    }
    $file = Get-Item -LiteralPath $path
    [pscustomobject]@{Year=$yr;Bytes=$file.Length;SHA256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash;URL=$url}
}
$results | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $OutputDirectory 'download_manifest.json') -Encoding utf8
$results | Select-Object Year,Bytes,SHA256 | Format-Table -AutoSize
