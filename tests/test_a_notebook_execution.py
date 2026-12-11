"""Execute every generated code cell on a synthetic compressed dataset."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import uuid

import pytest

from test_data_a import make_synthetic_source

ROOT = Path(__file__).resolve().parents[1]


def test_complete_notebook_executes_on_synthetic_archive(tmp_path):
    pytest.importorskip('IPython')
    notebook = json.loads((ROOT / 'notebooks/A_data_preparation.ipynb').read_text(encoding='utf-8'))
    # Short owned paths keep original CCPD-style basenames within Windows MAX_PATH.
    run = ROOT / 'reports/runs' / ('nb-' + uuid.uuid4().hex[:6])
    run.mkdir(parents=True)
    source = make_synthetic_source(run, count=25)
    mount = run / 'input'
    mount.mkdir()
    with tarfile.open(mount / 'CCPD2019.tar.xz', 'w:xz') as handle:
        for path in source.iterdir():
            handle.add(path, arcname=f'CCPD2019/ccpd_base/{path.name}')
    config = f'''
from pathlib import Path
SOURCE_URL = "https://www.kaggle.com/datasets/binh234/ccpd2019"
SOURCE_VERSION = "synthetic-fixture-v1"
SOURCE_OVERRIDE = {str(mount)!r}
RELEASE_ID = "release"
WORK_ROOT = Path({str(run / 'w')!r})
TARGET_COUNTS = {{"train": 8, "dev": 3, "test": 3}}
POOL_SIZE = 18
MIN_FREE_GIB = 0
PREVIEW_MODE = True
SOURCE_REVIEWED = False
REVIEWER_NAME = ""
RECIPIENT_NAME = ""
RECIPIENT_CONFIRMED = False
UPSTREAM_COMMIT = "02aaea15137c4d2fe662e57d257c6822356e9304"
WORK_ROOT.mkdir(parents=True,exist_ok=True)
POOL_ROOT = WORK_ROOT / "p"
OUTPUT = WORK_ROOT / RELEASE_ID
EXPORTS = WORK_ROOT / "exports"
CONTRACT = CODE_ROOT / "docs/plan/data-contract.json"
'''
    sources = []
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        text = ''.join(cell['source'])
        if cell['id'] == 'a-bootstrap':
            text = text.replace("Path('/kaggle/working')", f'Path({str(run / "c")!r})')
        if cell['id'] == 'a-config':
            text = config
        if cell['id'] == 'a-audit':
            text = text.replace('legacy=Path("/kaggle/working/source-audit")', 'legacy=None')
        sources.append((cell['id'], text))
    program = ('namespace={}\n'
               f'cells={sources!r}\n'
               'for identifier,source in cells:\n'
               '    print("EXECUTING",identifier,flush=True)\n'
               '    exec(compile(source,identifier,"exec"),namespace)\n'
               'assert namespace["verified"]["status"] == "PASS"\n'
               'assert namespace["selfchecks"]["status"] == "PASS"\n'
               'assert namespace["handoff"]["G1"] != "PASS"\n'
               'assert not namespace["handoff"]["ready_for_recipient_smoke"]\n'
               'assert (namespace["OUTPUT"] / "train-dev/consumer-code/src/alpr/data/preprocessing.py").is_file()\n')
    script = run / 'execute.py'
    script.write_text(program, encoding='utf-8')
    environment = os.environ.copy()
    environment['PYTHONIOENCODING'] = 'utf-8'
    result = subprocess.run([sys.executable, str(script)], env=environment, capture_output=True, text=True, encoding='utf-8')
    (run / 'execution.log').write_text(result.stdout + result.stderr, encoding='utf-8')
    assert result.returncode == 0, (result.stdout + result.stderr)[-15000:]
