"""Validate held-out M4 inputs before any inference."""

import argparse
from pathlib import Path

from optimal_c.baselines.preflight import prepare
from optimal_c.baselines.run import load_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    prepare(load_config(parser.parse_args().config, system="original"))
