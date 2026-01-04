"""
CANE Command Line Interface
"""

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import CANEConfig
from .core.runner import CANERunner


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="cane",
        description="CANE - Constraint Attribution & Null Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  cane run --config configs/default.yaml --out outputs/my_run
  cane release --out outputs/cane_release_run

For more information, see the README.md file.
        """,
    )
    parser.add_argument(
        "--version", action="version", version=f"CANE {__version__}"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run command
    run_parser = subparsers.add_parser(
        "run", help="Run CANE with a custom configuration"
    )
    run_parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to configuration YAML file",
    )
    run_parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output directory for results",
    )
    run_parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose output"
    )

    # Release command
    release_parser = subparsers.add_parser(
        "release", help="Run curated release configuration (<3 min CPU)"
    )
    release_parser.add_argument(
        "--out",
        type=str,
        default="outputs/cane_release_run",
        help="Output directory for results",
    )
    release_parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose output"
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "run":
        run_command(args)
    elif args.command == "release":
        release_command(args)


def run_command(args):
    """Execute the 'run' command."""
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    config = CANEConfig.from_yaml(config_path)
    config.out_dir = Path(args.out)

    print(f"CANE v{__version__} - Running with config: {config_path}")
    print(f"Output directory: {config.out_dir}")

    runner = CANERunner(config, verbose=args.verbose)
    runner.run()

    print(f"\nComplete. Results saved to: {config.out_dir}")


def release_command(args):
    """Execute the 'release' command with curated settings."""
    # Find release config relative to package
    package_dir = Path(__file__).parent.parent
    release_config_path = package_dir / "configs" / "release.yaml"

    if not release_config_path.exists():
        # Try current working directory
        release_config_path = Path("configs/release.yaml")

    if not release_config_path.exists():
        print("Error: release.yaml not found. Creating default release config...")
        config = CANEConfig.release_defaults()
    else:
        config = CANEConfig.from_yaml(release_config_path)

    config.out_dir = Path(args.out)

    print(f"CANE v{__version__} - Release Run")
    print(f"Output directory: {config.out_dir}")

    runner = CANERunner(config, verbose=args.verbose)
    runner.run()

    print(f"\nComplete. Results saved to: {config.out_dir}")


if __name__ == "__main__":
    main()
