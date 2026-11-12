param(
    [switch]$Check,
    [switch]$InitOnly,
    [string]$EnvFile = '.env'
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$storageRoot = Join-Path $projectRoot '.runtime'
$envPath = if ([IO.Path]::IsPathRooted($EnvFile)) { $EnvFile } else { Join-Path $projectRoot $EnvFile }
$envPath = [IO.Path]::GetFullPath($envPath)
# uv's env-file parser treats backslashes as escapes and splits unescaped spaces.
# Keep the native path for filesystem operations; encode only the uv argument.
$uvEnvPath = $envPath.Replace('\', '/').Replace(' ', '\ ')

# Set paths before uv or Python imports cache-aware libraries.
$localPaths = [ordered]@{
    UV_CACHE_DIR = 'uv-cache'
    UV_PYTHON_INSTALL_DIR = 'python'
    UV_PYTHON_CACHE_DIR = 'python-cache'
    UV_PYTHON_BIN_DIR = 'python-bin'
    UV_TOOL_DIR = 'uv-tools'
    UV_TOOL_BIN_DIR = 'uv-bin'
    UV_CREDENTIALS_DIR = 'uv-credentials'
    HF_HOME = 'huggingface'
    HF_HUB_CACHE = 'huggingface/hub'
    HUGGINGFACE_HUB_CACHE = 'huggingface/hub'
    HF_XET_CACHE = 'huggingface/xet'
    HF_ASSETS_CACHE = 'huggingface/assets'
    HF_MODULES_CACHE = 'huggingface/modules'
    TORCH_HOME = 'torch'
    TORCH_EXTENSIONS_DIR = 'torch-extensions'
    TORCHINDUCTOR_CACHE_DIR = 'torchinductor'
    TRITON_CACHE_DIR = 'triton'
    CUDA_CACHE_PATH = 'cuda'
    NUMBA_CACHE_DIR = 'numba'
    MPLCONFIGDIR = 'matplotlib'
    PIP_CACHE_DIR = 'pip-cache'
    XDG_CACHE_HOME = 'cache'
    XDG_CONFIG_HOME = 'config'
    XDG_DATA_HOME = 'data'
    VIENEU_HOME = 'vieneu'
    TEMP = 'tmp'
    TMP = 'tmp'
    TMPDIR = 'tmp'
}

$previousValues = @{}
try {
    foreach ($entry in $localPaths.GetEnumerator()) {
        $previousValues[$entry.Key] = [Environment]::GetEnvironmentVariable($entry.Key, 'Process')
        $path = Join-Path $storageRoot $entry.Value
        New-Item -ItemType Directory -Path $path -Force | Out-Null
        [Environment]::SetEnvironmentVariable($entry.Key, $path, 'Process')
    }
    $previousValues['UV_PROJECT_ENVIRONMENT'] = [Environment]::GetEnvironmentVariable('UV_PROJECT_ENVIRONMENT', 'Process')
    [Environment]::SetEnvironmentVariable('UV_PROJECT_ENVIRONMENT', (Join-Path $projectRoot '.venv'), 'Process')

    Write-Host "Project: $projectRoot"
    Write-Host "Cache, downloads and temporary files: $storageRoot"
    Write-Host "API configuration: $envPath"
    if ($Check) {
        foreach ($key in $localPaths.Keys) {
            Write-Host "$key=$([Environment]::GetEnvironmentVariable($key, 'Process'))"
        }
        return
    }
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw 'uv was not found in PATH. Install uv or run from a terminal where uv is available.'
    }

    Push-Location -LiteralPath $projectRoot
    try {
        if (-not (Test-Path -LiteralPath $envPath)) {
            # Python handles UTF-8 profile names consistently on Windows PowerShell 5.1.
            $initializeConfig = @'
import secrets
import sys
from pathlib import Path
import yaml

root = Path.cwd()
config = yaml.safe_load((root / 'config.yaml').read_text(encoding='utf-8'))
profile = next((name for name, entry in config.get('backbone_configs', {}).items()
                if entry.get('mode') == 'v3turbo' and entry.get('adapter_voices_dir')), None)
if not profile:
    raise SystemExit('No shared LoRA profile found in config.yaml.')
text = (root / '.env.voice-pro.example').read_text(encoding='utf-8')
text = text.replace('VIENEU_API_KEY=replace_with_your_key', 'VIENEU_API_KEY=' + secrets.token_urlsafe(32))
text = text.replace('VIENEU_MODEL_PROFILE=\n', 'VIENEU_MODEL_PROFILE="' + profile + '"\n')
text += '\nHOST=127.0.0.1\nPORT=8000\n'
with Path(sys.argv[1]).open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
'@
            # Passing the source through stdin avoids native argument quoting differences.
            $initializeConfig | & uv run --extra cuda --no-env-file python - $envPath
            if ($LASTEXITCODE -ne 0) {
                throw "Could not initialize API configuration (exit code $LASTEXITCODE)."
            }
            Write-Host 'Created configuration with the shared LoRA backbone and a generated API key.'
        }
        elseif (-not (Test-Path -LiteralPath $envPath -PathType Leaf)) {
            throw "API configuration is not a file: $envPath"
        }
        Write-Host "API key is stored in: $envPath"
        if ($InitOnly) { return }
        Write-Host 'Default API: http://127.0.0.1:8000 (HOST/PORT in the config can override this)'
        Write-Host 'Default API docs: http://127.0.0.1:8000/docs'
        Write-Host 'Press Ctrl+C to stop the API server.'
        & uv run --extra cuda --env-file $uvEnvPath python -u -m apps.openai_speech
        if ($LASTEXITCODE -ne 0) {
            throw "VieNeu API exited with code $LASTEXITCODE."
        }
    }
    finally {
        Pop-Location
    }
}
finally {
    foreach ($key in $previousValues.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previousValues[$key], 'Process')
    }
}
