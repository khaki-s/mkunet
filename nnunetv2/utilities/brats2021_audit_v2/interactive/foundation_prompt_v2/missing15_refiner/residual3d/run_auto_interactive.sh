#!/usr/bin/env bash
# Keep the installed nnU-Net network classes used by the nnInteractive model.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../../../../../.." && pwd)
python_bin=${BRATS_PYTHON:-/database2/chujingyi_env/nninteractive/bin/python}
deps="$(cd "$(dirname "$python_bin")/.." && pwd)/sam3_refiner_deps"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
exec "$python_bin" -I -B -u - "$repo" "$deps" "$@" <<'PY'
from pathlib import Path
import sys

import nnunetv2.utilities

repo, deps = map(Path, sys.argv[1:3])
nnunetv2.utilities.__path__.append(str(repo / "nnunetv2" / "utilities"))
sys.path.append(str(deps))
sys.argv = [sys.argv[0], *sys.argv[3:]]

from nnunetv2.utilities.brats2021_audit_v2.interactive.foundation_prompt_v2.missing15_refiner.residual3d.auto_interactive import main
main()
PY
