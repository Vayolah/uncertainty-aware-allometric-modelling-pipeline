import contextlib
import io
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd

import config
import uncertainty_aware_allometric_pipeline as current
import methods.pipeline as pipeline

original = {'__name__': 'baseline'}
exec(compile(subprocess.check_output(
    ['git', 'show', 'HEAD:uncertainty_aware_allometric_pipeline.py'], text=True),
    'baseline', 'exec'), original)

rng = np.random.default_rng(42)
dbh = np.linspace(2, 15, 16)
df = pd.DataFrame({'cohort': np.repeat([5, 6], 16),
                   'dbh': np.tile(dbh, 2),
                   'height': np.tile(2 + dbh ** 0.8, 2) * rng.uniform(.9, 1.1, 32),
                   'agb': np.tile(dbh ** 2, 2) * rng.uniform(.8, 1.2, 32)})
config.B_BOOTSTRAP = 20
config.COHORTS = None
original['prepare_data'] = pipeline.prepare_data = lambda _: (df, True)

with tempfile.TemporaryDirectory(dir='.') as output:
    config.OUTPUT_DIR = output
    for alpha in (0, 1):
        config.ALPHA = alpha
        snapshots = []
        for main in (original['main'], current.main):
            console = io.StringIO()
            with contextlib.redirect_stdout(console):
                main()
            workbook = os.path.join(output, 'allometric_pipeline_results.xlsx')
            sheets = pd.read_excel(workbook, sheet_name=None)
            images = {name: open(os.path.join(output, name), 'rb').read()
                      for name in os.listdir(output) if name.endswith('.png')}
            snapshots.append((console.getvalue(), sheets, images))
        old, new = snapshots
        assert old[0] == new[0], 'console output differs'
        assert old[1].keys() == new[1].keys()
        for sheet in old[1]:
            pd.testing.assert_frame_equal(old[1][sheet], new[1][sheet])
        assert old[2] == new[2], 'diagnostic figures differ'
        print(f'alpha={alpha}: console, workbook and {len(old[2])} figures match')

    with contextlib.redirect_stdout(io.StringIO()):
        assert current.run_pipeline(df.iloc[:4], 'dbh', 5, True) is None
        assert current.run_pipeline(df.iloc[:16], 'dbh_h', 5, False) is None
        assert original['run_pipeline'](df.iloc[:4], 'dbh', 5, True) is None
        assert original['run_pipeline'](df.iloc[:16], 'dbh_h', 5, False) is None
    print('skip paths match')

for name, value in original.items():
    if callable(value) and getattr(value, '__module__', None) == 'baseline':
        assert hasattr(current, name), name
print('all public functions available from entry module')