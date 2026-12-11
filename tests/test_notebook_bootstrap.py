"""Exercise a reused Python kernel with stale alpr modules and audit variables."""
import json
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_bootstrap_replaces_cached_modules_and_stale_results(tmp_path):
    make_bootstrap = runpy.run_path(str(ROOT / 'scripts/build_a_notebook.py'))['make_bootstrap']
    files = {
        'src/alpr/__init__.py': '',
        'src/alpr/data/__init__.py': '',
        'src/alpr/data/audit.py': 'TOOL_VERSION = "fresh-v1"\n',
    }
    first = make_bootstrap(files, str(tmp_path))
    changed = {**files, 'src/alpr/data/audit.py': 'TOOL_VERSION = "fresh-v2"\n'}
    second = make_bootstrap(changed, str(tmp_path))
    # Subprocess keeps sys.modules changes away from the test runner's real alpr imports.
    program = (
        'import sys,types\n'
        'for name in ["alpr", "alpr.data", "alpr.data.audit"]:\n'
        '    module = types.ModuleType(name)\n'
        '    module.__path__ = []\n'
        '    sys.modules[name] = module\n'
        'state = {"audit":{"sample_N":0}, "mount":"old-mount"}\n'
        f'exec({first!r},state)\n'
        'assert state["_audit_module"].TOOL_VERSION == "fresh-v1"\n'
        'assert "audit" not in state and "mount" not in state\n'
        'first_path = state["_audit_module"].__file__\n'
        'state["audit"] = {"sample_N":0}\n'
        f'exec({second!r},state)\n'
        'assert state["_audit_module"].TOOL_VERSION == "fresh-v2"\n'
        'assert state["_audit_module"].__file__ != first_path\n'
        'assert "audit" not in state\n'
    )
    result = subprocess.run([sys.executable, '-c', program], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_notebook_rejects_old_audit_before_display():
    notebook = json.loads((ROOT / 'notebooks/A_data_preparation.ipynb').read_text(encoding='utf-8'))
    cell = next(''.join(c['source']) for c in notebook['cells']
                if c['cell_type'] == 'code' and 'from IPython.display import display' in ''.join(c['source']))
    # Execute the actual generated guard without requiring IPython in test dependencies.
    guard = cell.split('from IPython.display import display')[0]
    import pytest
    with pytest.raises(RuntimeError, match='stale'):
        exec(guard, {'audit': {'sample_N': 0}})
