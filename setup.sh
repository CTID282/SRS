#!/usr/bin/env bash
# Create .venv (Python 3.11) with the exact dependency set used for the released results.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
venv="$root/.venv"
git submodule update --init  # openpi, LIBERO (no recursive submodules needed)
if [ ! -x "$venv/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.11 --seed "$venv"
  elif command -v conda >/dev/null 2>&1; then
    conda create --prefix "$venv" python=3.11 pip -y
  else
    echo 'Need uv or conda to create a Python 3.11 environment.' >&2; exit 1
  fi
fi
py="$venv/bin/python"
"$py" -c 'import sys; assert sys.version_info[:2]==(3,11), "Python 3.11 required"'
if command -v uv >/dev/null 2>&1; then uv_bin=$(command -v uv); else "$py" -m pip install uv; uv_bin="$venv/bin/uv"; fi
# requirements.lock is a full, known-good dependency closure; install it as-is
# (--no-deps) instead of re-resolving openpi's own constraints over it.
"$uv_bin" pip install --python "$py" --no-deps -r requirements.lock
"$uv_bin" pip install --python "$py" --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0+cpu'
"$py" - <<'PY'
from pathlib import Path
import site
root = Path.cwd()
paths = [root, root/'LIBERO', root/'openpi/src', root/'openpi/packages/openpi-client/src']
(Path(site.getsitepackages()[0])/'srs.pth').write_text('\n'.join(map(str, paths)) + '\n')
PY
echo "Done. Activate with: source .venv/bin/activate"
echo "MuJoCo EGL rendering needs system libraries: sudo apt-get install libgl1 libegl1 libglvnd0"
