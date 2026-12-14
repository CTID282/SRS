"""Shared environment setup for the training and evaluation scripts."""
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def prepare_libero_config(work_dir):
    """Write LIBERO's config file up front so importing LIBERO never prompts on stdin."""
    benchmark = (ROOT / "LIBERO/libero/libero").resolve()
    paths = dict(benchmark_root=benchmark, bddl_files=benchmark / "bddl_files",
                 init_states=benchmark / "init_files", assets=benchmark / "assets",
                 datasets=benchmark.parent / "datasets")
    for key in ("benchmark_root", "bddl_files", "init_states", "assets"):
        if not paths[key].is_dir():
            raise RuntimeError(f"LIBERO {key} directory missing: {paths[key]} "
                               "(run `git submodule update --init`)")
    config_dir = Path(work_dir) / "libero_config"
    config_dir.mkdir(parents=True, exist_ok=True)
    # JSON is valid YAML.
    atomic_json(config_dir / "config.yaml", {k: str(v) for k, v in paths.items()})
    return config_dir


def child_env(gpu, work_dir):
    """Environment for a training/evaluation process pinned to one GPU."""
    env = dict(os.environ)
    # Prefer the cuDNN shipped in the active environment over any system copy.
    site = Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    cudnn = site / "nvidia/cudnn/lib"
    if cudnn.is_dir():
        env["LD_LIBRARY_PATH"] = ":".join(filter(None, [str(cudnn), env.get("LD_LIBRARY_PATH", "")]))
        preloads = [str(p) for p in sorted(cudnn.glob("libcudnn*.so.9"))]
        env["LD_PRELOAD"] = ":".join(filter(None, preloads + [env.get("LD_PRELOAD", "")]))
    env.update(
        PYTHONPATH=":".join(filter(None, [str(ROOT), str(ROOT / "LIBERO"), env.get("PYTHONPATH", "")])),
        CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu),
        MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
        LIBERO_CONFIG_PATH=str(prepare_libero_config(work_dir)),
        XLA_PYTHON_CLIENT_PREALLOCATE="false", PYTHONUNBUFFERED="1",
        JAX_COMPILATION_CACHE_DIR=str(Path(work_dir) / "jax_cache"),
    )
    # The pi0.5 checkpoint and tokenizer are downloaded here on first use.
    env.setdefault("OPENPI_DATA_HOME", str(ROOT / "openpi"))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(var, "8")
    return env
