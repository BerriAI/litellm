import asyncio
import unittest

from litellm.proxy.utils import _UpstreamStreamBoundary


class TestUpstreamStreamBoundaryNone(unittest.TestCase):
    def test_upstream_stream_boundary_handles_none_safely(self):
        boundary = _UpstreamStreamBoundary(None)

        async def collect():
            return [chunk async for chunk in boundary]

        chunks = asyncio.run(collect())
        self.assertEqual(chunks, [])
