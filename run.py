"""
Entry point for the Sentiment & Tabular Analysis project.

Usage:
    python -X utf8 run.py --dataset imdb
    python -X utf8 run.py --dataset imdb --deep --max-samples 3000
    python -X utf8 run.py --all
    python -X utf8 run.py --all --deep
"""

import os
import sys

# Ensure site-packages and installed libraries are preferred over any
# project-local folders (e.g., a local `datasets/`) that could shadow
# installed packages like HuggingFace `datasets`.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# Move project root to the end of sys.path if present
sys.path = [p for p in sys.path if os.path.abspath(p) != PROJECT_ROOT] + [PROJECT_ROOT]

# Ensure src/ is importable (but after site-packages)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if os.path.abspath(SRC_DIR) not in [os.path.abspath(p) for p in sys.path]:
    sys.path.insert(len(sys.path), SRC_DIR)

# If a project-local `datasets/` folder exists it can shadow the installed
# HuggingFace `datasets` package. Try to locate and import the installed
# package from site-packages and inject it into `sys.modules` before other
# imports occur.
def _ensure_installed_datasets_preferred(proj_root=PROJECT_ROOT):
    import importlib.util as _il, sys as _sys, os as _os, site as _site
    # If there's no project-local datasets folder, nothing to do
    local_ds = os.path.join(proj_root, 'datasets')
    if not os.path.exists(local_ds):
        return

    # Build candidate site-packages/search paths to look for an installed `datasets` package
    candidates = []
    try:
        candidates.extend(_site.getsitepackages())
    except Exception:
        pass
    try:
        usr = _site.getusersitepackages()
        if usr:
            candidates.append(usr)
    except Exception:
        pass
    # Include common prefixes
    for pfx in [_sys.prefix, getattr(_sys, 'exec_prefix', None)]:
        if pfx:
            candidates.append(pfx)
    # Also include existing sys.path entries (excluding the project root)
    for p in _sys.path:
        try:
            p_abs = _os.path.abspath(p)
        except Exception:
            continue
        if p_abs == _os.path.abspath(proj_root):
            continue
        candidates.append(p_abs)

    seen = set()
    for base in candidates:
        if not base:
            continue
        base = _os.path.abspath(base)
        if base in seen:
            continue
        seen.add(base)
        # check common site-packages locations relative to base
        paths_to_check = [
            base,
            _os.path.join(base, 'Lib', 'site-packages'),
            _os.path.join(base, 'lib', f'python{sys.version[:3]}', 'site-packages'),
            _os.path.join(base, 'lib', 'site-packages'),
            _os.path.join(base, 'site-packages'),
        ]
        for p in paths_to_check:
            try:
                candidate = _os.path.join(p, 'datasets')
                init_py = _os.path.join(candidate, '__init__.py')
                if _os.path.isdir(candidate) and _os.path.exists(init_py):
                    try:
                        spec = _il.spec_from_file_location('datasets', init_py)
                        if spec and spec.loader:
                            mod = _il.module_from_spec(spec)
                            spec.loader.exec_module(mod)
                            _sys.modules['datasets'] = mod
                            return
                    except Exception:
                        continue
            except Exception:
                continue


_ensure_installed_datasets_preferred()

from report_generator import main

if __name__ == "__main__":
    main()
