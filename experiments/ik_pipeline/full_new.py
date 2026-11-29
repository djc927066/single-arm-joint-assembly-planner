"""Full pipeline with the reordered IK catalogue (reordered.py) and the joint-time space-time conflict search
(experiments/spacetime_conflict/full_time.py). Mainline files are not changed: both are replaced in-process.

    python -X utf8 -m experiments.ik_pipeline.full_new --model triangular_frame6 --quiet --no-prices \
        --cache-dir <new empty dir> --output-dir <dir>
"""
from __future__ import annotations

import sys


def main():
    import lattice_joint.merged.pipeline as P
    from experiments.spacetime_conflict import full_time
    from .reordered import build_instance
    P.build_instance = build_instance
    return full_time.main()          # full_time pins --catalogue lazy, so this patched build_instance is the one used


if __name__ == "__main__":
    sys.exit(main())
