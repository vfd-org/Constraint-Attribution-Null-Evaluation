#!/usr/bin/env python3
"""
CANE Release Runner

Convenience script to run the curated release configuration.
Equivalent to: cane release --out outputs/cane_release_run
"""

import sys
from pathlib import Path

# Add parent directory to path for development
sys.path.insert(0, str(Path(__file__).parent.parent))

from cane.config import CANEConfig
from cane.core.runner import CANERunner
from cane import __version__


def main():
    """Run CANE with release configuration."""
    print(f"CANE v{__version__} - Release Run")
    print("=" * 60)

    # Use release defaults
    config = CANEConfig.release_defaults()

    # Allow output directory override from command line
    if len(sys.argv) > 1:
        config.out_dir = Path(sys.argv[1])

    print(f"Output directory: {config.out_dir}")
    print(f"Seed: {config.seed}")
    print(f"Samples: {config.n_samples}")
    print(f"Betas: {config.betas}")
    print("=" * 60)

    # Run
    runner = CANERunner(config, verbose=True)
    runner.run()

    print("\nRelease run complete!")
    print(f"Results: {config.out_dir}")


if __name__ == "__main__":
    main()
