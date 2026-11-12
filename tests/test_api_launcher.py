"""Exercise Windows launcher argument passing through the real uv executable."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell launcher")
def test_launcher_loads_env_file_with_windows_separators_and_spaces(tmp_path):
    powershell = shutil.which("powershell.exe")
    uv = shutil.which("uv.exe")
    if not powershell or not uv:
        pytest.skip("Requires Windows PowerShell and uv")
    config = tmp_path / "API settings.env"
    config.write_text("LAUNCHER_ENV_PROBE=ready\n", encoding="utf-8")
    environment = dict(os.environ, LAUNCHER_SCRIPT=str(
        Path(__file__).resolve().parents[1] / "run_api_local.ps1"),
        LAUNCHER_ENV_FILE=str(config), LAUNCHER_UV=uv)
    # Replace only server startup with a tiny Python process. Keep the actual
    # launcher path construction, PowerShell argument passing, and uv env parser.
    command = r"""
function uv {
    $launchArgs = @($args)
    $index = [Array]::IndexOf($launchArgs, '--env-file')
    if ($index -lt 0) { throw 'Missing --env-file' }
    $configPath = $launchArgs[$index + 1]
    'import os; assert os.environ.get("LAUNCHER_ENV_PROBE") == "ready"; print("ENV_FILE_LOADED")' |
        & $env:LAUNCHER_UV run --no-sync --env-file $configPath python -
}
& $env:LAUNCHER_SCRIPT -EnvFile $env:LAUNCHER_ENV_FILE
"""
    result = subprocess.run([powershell, "-NoProfile", "-ExecutionPolicy", "Bypass",
                             "-Command", command], cwd=tmp_path, env=environment,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ENV_FILE_LOADED" in result.stdout
    assert config.read_text(encoding="utf-8") == "LAUNCHER_ENV_PROBE=ready\n"
