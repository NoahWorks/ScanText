# 摹字 MoType 安装时下载/增量更新数据(模型/字体)
# 逐文件比对清单版本与 SHA256: 本地已是最新就跳过, 只下载变化/缺失文件(增量小)。
# 断点续传(curl -C -) + 逐文件哈希校验; 失败退出码非 0, 安装器弹窗重试/离线提示。
param([Parameter(Mandatory=$true)][string]$InstDir)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$manifest = Get-Content (Join-Path $InstDir 'data-manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
Write-Host "数据清单版本 $($manifest.version) 构建 $($manifest.build), 共 $($manifest.files.Count) 个文件, 正在比对本地…"

function Test-FileHash([string]$Path, [string]$Sha) {
    if (-not (Test-Path $Path)) { return $false }
    return (Get-FileHash $Path -Algorithm SHA256).Hash.ToLower() -eq $Sha.ToLower()
}

$todo = @($manifest.files | Where-Object {
    -not (Test-FileHash (Join-Path $InstDir ($_.path -replace '/', '\')) $_.sha256) })
if ($todo.Count -eq 0) {
    Write-Host "[最新] 本地模型与字体已是最新版本, 无需下载"
    exit 0
}
$totalMB = [math]::Round(($todo | Measure-Object size -Sum).Sum / 1MB, 1)
Write-Host "[增量更新] 需下载 $($todo.Count) 个变化文件, 共 $totalMB MB (其余 $($manifest.files.Count - $todo.Count) 个已最新跳过)"

$i = 0
foreach ($f in $todo) {
    $i++
    $dest = Join-Path $InstDir ($f.path -replace '/', '\')
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    $part = $dest + '.zip.part'
    $url = $manifest.base_url + $f.asset
    $ok = $false
    foreach ($try in 1..3) {
        Write-Host "[$i/$($todo.Count)] $($f.path) ($([math]::Round($f.size/1MB,1)) MB) 第 $try 次, 断点续传…"
        & curl.exe -L -C - --retry 5 --retry-delay 3 --connect-timeout 20 -o $part $url
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[失败] 下载中断(退出码 $LASTEXITCODE), 已下部分保留, 重试续传"
            continue
        }
        if (Test-FileHash $part $f.asset_sha256) { $ok = $true; break }
        Write-Host "[校验失败] $($f.path) 哈希对不上, 删除重下"
        Remove-Item $part -Force -ErrorAction SilentlyContinue
    }
    if (-not $ok) {
        Write-Host "[错误] $($f.path) 下载失败。请检查网络后在安装器里点重试; 离线时无法完成数据更新。"
        exit 1
    }
    $zip = $dest + '.zip'
    Move-Item $part $zip -Force
    Expand-Archive -Path $zip -DestinationPath $InstDir -Force
    Remove-Item $zip -Force -ErrorAction SilentlyContinue
    if (-not (Test-FileHash $dest $f.sha256)) {
        Write-Host "[错误] 解压后文件校验失败: $($f.path)"
        exit 2
    }
}
Write-Host "[完成] 数据已更新到最新, 装完即可用"
exit 0
