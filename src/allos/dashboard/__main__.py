"""Support python -m allos.dashboard."""

import sys

from . import main

if __name__ == "__main__":
    main(["dashboard", *sys.argv[1:]])
