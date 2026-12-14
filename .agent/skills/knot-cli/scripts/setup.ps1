# Knot CLI 安装助手（Windows PowerShell）。
#
# 用法：
#   powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 start [-Env test]
#   powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 wait
#
# 环境：默认连接正式环境（knot.woa.com）。仅当用户明确要求使用测试环境时，才加 -Env test
# （连接 test.knot.woa.com）。wait 会自动沿用 start 时的环境，无需再指定。
#
# 退出码：
#   0   knot-cli 已安装可用
#   10  用户尚未确认，稍后可再次执行 wait
#   11  授权已过期或被拒绝，需要重新执行 start
#   1   其他失败（网络、安装失败等）
#   2   参数错误
#
# 环境变量（一般无需设置）：
#   KNOT_ENV                 prod（默认）或 test，等价于 -Env，命令行参数优先
#   KNOT_SETUP_BASE_URL      直接指定授权服务地址，优先级高于 KNOT_ENV 和 -Env
#   KNOT_SETUP_WAIT_SECONDS  单次 wait 最长等待秒数，默认 100

param(
  [Parameter(Position = 0)]
  [ValidateSet('start', 'wait')]
  [string]$Action = 'start',

  [Alias('Env')]
  [string]$TargetEnv = ''
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$ProdBaseUrl = 'https://knot.woa.com/apigw/api/v1/knot-cli/setup'
$TestBaseUrl = 'https://test.knot.woa.com/apigw/api/v1/knot-cli/setup'
$EnvName = if ($TargetEnv) { $TargetEnv } elseif ($env:KNOT_ENV) { $env:KNOT_ENV } else { 'prod' }
$EnvName = $EnvName.ToLowerInvariant()
if ($env:KNOT_SETUP_BASE_URL) {
  $BaseUrl = $env:KNOT_SETUP_BASE_URL
} elseif ($EnvName -eq 'prod') {
  $BaseUrl = $ProdBaseUrl
} elseif ($EnvName -eq 'test') {
  $BaseUrl = $TestBaseUrl
} else {
  Write-Host "不支持的环境：$EnvName（可选 prod 或 test）" -ForegroundColor Red
  exit 2
}
$WaitSeconds = if ($env:KNOT_SETUP_WAIT_SECONDS) { [int]$env:KNOT_SETUP_WAIT_SECONDS } else { 100 }
$PollSleep = 3

$StateDir = Join-Path $env:USERPROFILE '.knot-cli-setup'
$PendingFile = Join-Path $StateDir 'pending.json'
$LockFile = Join-Path $StateDir 'lock'

$ExitFail = 1
$ExitRetry = 10
$ExitRestart = 11

function Get-Now { [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() }

function Format-Clock([long]$Epoch) {
  [DateTimeOffset]::FromUnixTimeSeconds($Epoch).ToLocalTime().ToString('HH:mm')
}

function Find-KnotCli {
  $cmd = Get-Command knot-cli -ErrorAction SilentlyContinue
  if ($cmd) { return $cmd.Source }
  $fallback = Join-Path $env:USERPROFILE 'background_agent_cli\bin\knot-cli.exe'
  if (Test-Path $fallback) { return $fallback }
  return $null
}

# 已安装且能正常运行时打印信息并返回 $true。
function Test-Installed {
  $bin = Find-KnotCli
  if (-not $bin) { return $false }
  try { $ver = (& $bin --version 2>$null | Select-Object -First 1) } catch { return $false }
  if (-not $ver) { return $false }
  Write-Host "knot-cli 已安装：$bin（$ver）"
  if (-not (Get-Command knot-cli -ErrorAction SilentlyContinue)) {
    $dir = Split-Path $bin
    Write-Host "提示：当前终端暂时找不到 knot-cli，请先执行 `$env:Path = `"$dir;`$env:Path`"，或直接使用完整路径 $bin"
  }
  return $true
}

function Initialize-StateDir {
  if (-not (Test-Path $StateDir)) { New-Item -ItemType Directory -Path $StateDir | Out-Null }
  # 仅当前用户可访问
  try { & icacls $StateDir /inheritance:r /grant:r "${env:USERNAME}:(OI)(CI)F" | Out-Null } catch { }
}

# 文件锁：独占打开锁文件，进程退出后自动释放。
function Lock-State {
  for ($i = 0; $i -lt 10; $i++) {
    try {
      $script:LockStream = [IO.File]::Open($LockFile, 'OpenOrCreate', 'ReadWrite', 'None')
      return
    } catch { Start-Sleep -Seconds 1 }
  }
  Write-Host '另一个安装任务正在进行，请稍后再试' -ForegroundColor Red
  exit $ExitFail
}

# 返回 Code（HTTP 状态码）、Biz（响应体 code：0 成功，429 过于频繁，400 参数无效）与 Data。
function Invoke-Api([string]$Path, [hashtable]$Body) {
  try {
    $json = $Body | ConvertTo-Json -Compress
    $resp = Invoke-RestMethod -Method Post -Uri "$BaseUrl$Path" -ContentType 'application/json' -Body $json -TimeoutSec 15
    return @{ Code = 200; Biz = [int]$resp.code; Data = $resp.data }
  } catch {
    $code = 0
    if ($_.Exception.Response) { $code = [int]$_.Exception.Response.StatusCode }
    return @{ Code = $code; Biz = -1; Data = $null }
  }
}

# 读取本地缓存的授权请求，存在且未过期返回对象；过期或损坏则清理并返回 $null。
function Read-Pending {
  if (-not (Test-Path $PendingFile)) { return $null }
  try { $p = Get-Content $PendingFile -Raw | ConvertFrom-Json } catch { $p = $null }
  if (-not $p -or -not $p.device_code -or -not $p.verify_url -or [long]$p.expires_at -le (Get-Now)) {
    Remove-Item $PendingFile -Force -ErrorAction SilentlyContinue
    return $null
  }
  return $p
}

function Write-AuthLink($Pending) {
  $remain = [long]$Pending.expires_at - (Get-Now)
  Write-Host "【授权链接】$($Pending.verify_url)"
  Write-Host "【有效期】仅 5 分钟内有效，有效期至 $(Format-Clock $Pending.expires_at)（剩余约 $remain 秒）"
  Write-Host '请让用户立即在浏览器打开链接并点击「确认安装」，确认后回复「已确认」。'
}

function Register-Request {
  $name = ($env:COMPUTERNAME -replace '[^A-Za-z0-9._-]', '')
  if ($name.Length -gt 60) { $name = $name.Substring(0, 60) }
  $r = Invoke-Api '/register' @{ os = 'windows'; device_name = $name }
  if ($r.Code -eq 200 -and $r.Biz -eq 429) { Write-Host '请求过于频繁，请 1 分钟后再试' -ForegroundColor Red; return $null }
  if ($r.Code -ne 200 -or $r.Biz -ne 0 -or -not $r.Data.device_code) {
    Write-Host "发起授权失败（HTTP $($r.Code)，code $($r.Biz)），请检查网络后重试" -ForegroundColor Red
    return $null
  }
  $pending = [ordered]@{
    device_code = $r.Data.device_code
    request_id  = $r.Data.request_id
    verify_url  = $r.Data.verify_url
    base_url    = $BaseUrl
    os          = 'windows'
    expires_at  = (Get-Now) + [long]$r.Data.expires_in
  }
  [IO.File]::WriteAllText($PendingFile, ($pending | ConvertTo-Json -Compress))
  return [pscustomobject]$pending
}

function Invoke-Start {
  if (Test-Installed) { return 0 }
  Initialize-StateDir
  Lock-State
  $pending = Read-Pending
  if ($pending -and $pending.base_url -eq $BaseUrl) {
    Write-Host '检测到尚未完成的授权请求，沿用同一个链接。'
  } else {
    $pending = Register-Request
    if (-not $pending) { return $ExitFail }
  }
  if ($BaseUrl -eq $TestBaseUrl) { Write-Host '【环境】测试环境（test.knot.woa.com）' }
  Write-AuthLink $pending
  return 0
}

# 一次性命令只能取一次，无论安装成败都清理缓存；失败需要重新授权。
function Invoke-Install([string]$CommandB64) {
  Remove-Item $PendingFile -Force -ErrorAction SilentlyContinue
  try { $cmd = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($CommandB64)) } catch { $cmd = '' }
  if (-not $cmd) { Write-Host '安装命令解析失败，请重新执行 start' -ForegroundColor Red; return $ExitFail }
  Write-Host '已获得授权，正在安装 knot-cli ...'
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -Command $cmd | Out-Host
  if ($LASTEXITCODE -ne 0) {
    Write-Host '安装过程出错，需要重新授权后再试（重新执行 start）' -ForegroundColor Red
    return $ExitFail
  }
  if (-not (Test-Installed)) {
    Write-Host '安装已执行，但暂时无法运行 knot-cli，请重新打开终端后执行 knot-cli --version 检查' -ForegroundColor Red
    return $ExitFail
  }
  return 0
}

function Invoke-Wait {
  if (Test-Installed) { Remove-Item $PendingFile -Force -ErrorAction SilentlyContinue; return 0 }
  Initialize-StateDir
  Lock-State
  $pending = Read-Pending
  if (-not $pending) {
    Write-Host '没有进行中的授权请求，或请求已过期，请重新执行 start。'
    return $ExitRestart
  }
  if ($pending.base_url) { $script:BaseUrl = [string]$pending.base_url }
  $deadline = (Get-Now) + $WaitSeconds
  while ((Get-Now) -lt $deadline) {
    $r = Invoke-Api '/poll' @{ device_code = $pending.device_code }
    $status = if ($r.Data) { $r.Data.status } else { '' }
    $ok = ($r.Code -eq 200 -and $r.Biz -eq 0)
    if ($ok -and $status -eq 'approved') { return (Invoke-Install $r.Data.command_b64) }
    if ($ok -and $status -eq 'denied') {
      Remove-Item $PendingFile -Force -ErrorAction SilentlyContinue
      Write-Host '用户拒绝了这次安装请求。如需继续，请重新执行 start。'
      return $ExitRestart
    }
    if (($ok -and $status -eq 'expired') -or ($r.Code -eq 200 -and $r.Biz -eq 400)) {
      Remove-Item $PendingFile -Force -ErrorAction SilentlyContinue
      Write-Host '授权请求已过期或已失效，请重新执行 start。'
      return $ExitRestart
    }
    Start-Sleep -Seconds $PollSleep
  }
  if ([long]$pending.expires_at -le (Get-Now)) {
    Remove-Item $PendingFile -Force -ErrorAction SilentlyContinue
    Write-Host '授权请求已过期，请重新执行 start。'
    return $ExitRestart
  }
  Write-Host "用户还没有确认。链接有效期至 $(Format-Clock $pending.expires_at)，确认后可再次执行 wait。"
  return $ExitRetry
}

if ($Action -eq 'wait') { exit (Invoke-Wait) } else { exit (Invoke-Start) }
