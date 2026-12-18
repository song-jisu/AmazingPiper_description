#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
envdir="$HOME/.cache/amazingpiper-sim"
if [ ! -d "$envdir/lib/python3.12/site-packages/mujoco" ]; then
  python3.12 -m venv --without-pip "$envdir"
  python3.12 -m pip --python "$envdir/bin/python" install -r requirements.txt
fi
script=simulate.py
if [ "${1:-}" = "fusion" ]; then script=check_fusion.py; shift; fi
if [ "${1:-}" = "sam" ]; then script=sam_demo.py; shift; fi
if [ "${1:-}" = "single" ]; then script=single_demo.py; shift; fi
if [ "${1:-}" = "cloud" ]; then script=cloud_demo.py; shift; fi
if [ "${1:-}" = "surface" ]; then script=surface_demo.py; shift; fi
if [ "${1:-}" = "shapes" ]; then script=shape_demo.py; shift; fi
if [ "${1:-}" = "hand" ]; then script=bench.py; shift; fi
exec "$envdir/bin/python" "$script" "$@"
