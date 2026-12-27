import sys

import httpx2

if "httpx" not in sys.modules:
    httpx2.alias_httpx()
