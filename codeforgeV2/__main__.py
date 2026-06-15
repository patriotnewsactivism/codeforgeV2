"""
Entry point: python -m codeforgeV2
Boots the API server by default, or delegates to CLI.
"""
import sys
from codeforgeV2.cli.main import cli

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # Default: start API server
        sys.argv.extend(["serve"])
    cli()
