import asyncio

from .deadline import fetch
from .service import serve

if __name__ == "__main__":
    asyncio.run(serve(fetch, host="0.0.0.0"))
