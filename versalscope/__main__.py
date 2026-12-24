"""Allow `python -m versalscope ...` invocation."""

import sys

from versalscope.cli import main

if __name__ == "__main__":
    sys.exit(main())
