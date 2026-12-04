# ITK convergence oracle

This C++ program regenerates `tests/data/convergence_itk.json`, the native ITK
`WindowConvergenceMonitoringFunction<double>` outputs that
`tests/test_convergence.py` compares against. It is not part of the voxreg
runtime, build or test run.

The stored fixture used the ITK v5.4.7 monitor and spline fitter/control-point
function headers, whose SHA256s are recorded in the fixture, linked against a local
ITK 6.0 core SDK. Prefer ITK 5.4.7 for an independent rebuild:

```bash
cmake -S tests/data/itk_convergence_oracle -B build/convergence-oracle \
  -DITK_DIR=/path/to/ITK/lib/cmake/ITK-5.4
cmake --build build/convergence-oracle -j2
printf '%s\n' -0.7 -0.8 -0.9 | build/convergence-oracle/convergence_oracle 2
```

`-DITK_CONVERGENCE_HEADERS=...` overrides the monitor/fitter headers when linking
a different SDK. To check every stored sequence against a rebuilt oracle:

```python
import json
import subprocess
from pathlib import Path

import numpy as np

fixture = json.loads(Path("tests/data/convergence_itk.json").read_text())
for window, cases in fixture["expected"].items():
    for name, expected in cases.items():
        output = subprocess.check_output(
            ["build/convergence-oracle/convergence_oracle", window],
            input="\n".join(map(str, fixture["losses"][name])).encode(),
        )
        actual = [float(line) for line in output.splitlines()]
        np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=1e-12)
```
