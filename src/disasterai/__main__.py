"""Allow ``python -m disasterai``."""

import sys

from disasterai.cli import main

sys.exit(main())
