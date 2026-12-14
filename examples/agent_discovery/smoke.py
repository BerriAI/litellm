"""Run a single sample order with real model access. This can incur Bedrock charges."""

import argparse
import asyncio
import json
import os
import sys

from catalog import ROLES


async def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    os.environ["ROLE"] = parser.parse_args().role
    from agent import Order, app, lifespan, plan

    async with lifespan(app):
        result = await plan(Order(sku="AT-42", quantity=37, days=3, discount=15))
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    asyncio.run(run())
