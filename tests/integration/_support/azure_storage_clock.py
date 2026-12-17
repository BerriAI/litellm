"""An azure_storage logger loaded as a custom callback, whose clock a test moves forward so the Data Lake client's
hour passes within a run. The test writes the seconds to add to the file `AZURE_STORAGE_CLOCK_OFFSET_FILE` names"""

import os
import time
from pathlib import Path
from typing import Final

from litellm.integrations.azure_storage.azure_storage import AzureBlobStorageLogger


def _moved_clock() -> float:
    offset_file: Final = Path(os.environ["AZURE_STORAGE_CLOCK_OFFSET_FILE"])
    return time.time() + (float(offset_file.read_text()) if offset_file.exists() else 0.0)


logger: Final = AzureBlobStorageLogger(clock=_moved_clock)
