param(
    [switch]$SkipOllamaCreate
)

$ErrorActionPreference = 'Stop'

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$modelName = 'Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
$modelRelativePath = Join-Path 'models' $modelName
$modelPath = Join-Path $repositoryRoot $modelRelativePath
$downloadPath = Join-Path (Join-Path $env:USERPROFILE 'Downloads') $modelName
$expectedBytes = 2497280736L
$expectedSha256 = '2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e'

function Test-ExpectedModel([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $false
    }

    $file = Get-Item -LiteralPath $Path
    if ($file.Length -ne $expectedBytes) {
        throw "Unexpected model size at '$Path': $($file.Length) bytes. Expected $expectedBytes."
    }

    $actualSha256 = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualSha256 -ne $expectedSha256) {
        throw "Model checksum mismatch at '$Path'. Expected $expectedSha256, got $actualSha256."
    }

    return $true
}

$projectModelIsValid = Test-ExpectedModel $modelPath
if (-not $projectModelIsValid -and (Test-ExpectedModel $downloadPath)) {
    New-Item -ItemType Directory -Path (Split-Path -Parent $modelPath) -Force | Out-Null
    Copy-Item -LiteralPath $downloadPath -Destination $modelPath
    $projectModelIsValid = Test-ExpectedModel $modelPath
    Write-Host "Copied the verified model from Downloads to $modelPath"
}

if (-not $projectModelIsValid) {
    throw @"
The required Qwen3 4B Instruct 2507 Q4_K_M GGUF was not found.
Place '$modelName' in your Downloads folder or in '$((Join-Path $repositoryRoot 'models'))'.
Expected size: $expectedBytes bytes. Expected SHA-256: $expectedSha256.
"@
}

Write-Host "Verified $modelRelativePath ($expectedBytes bytes, SHA-256 $expectedSha256)."
Write-Host 'The repository Modelfile continues to define the Ollama model and its role.'

if (-not $SkipOllamaCreate) {
    $ollama = Get-Command ollama -ErrorAction SilentlyContinue
    if (-not $ollama) {
        throw 'Ollama was not found on PATH. Install/start Ollama, then run this script again.'
    }

    & $ollama.Source create qwen3-trading -f (Join-Path $repositoryRoot 'Modelfile')
    if ($LASTEXITCODE -ne 0) {
        throw "ollama create failed with exit code $LASTEXITCODE. Confirm the Ollama service is running, then rerun this script."
    }
}
