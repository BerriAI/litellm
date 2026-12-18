from typing import Final

LITELLM_BANNER: Final = """   ██╗     ██╗████████╗███████╗██╗     ██╗     ███╗   ███╗
   ██║     ██║╚══██╔══╝██╔════╝██║     ██║     ████╗ ████║
   ██║     ██║   ██║   █████╗  ██║     ██║     ██╔████╔██║
   ██║     ██║   ██║   ██╔══╝  ██║     ██║     ██║╚██╔╝██║
   ███████╗██║   ██║   ███████╗███████╗███████╗██║ ╚═╝ ██║
   ╚══════╝╚═╝   ╚═╝   ╚══════╝╚══════╝╚══════╝╚═╝     ╚═╝"""


LITELLM_BANNER_ASCII: Final = r"""    _       _____  _______  ______  _       _       __  __
   | |     |_   _||__   __||  ____|| |     | |     |  \/  |
   | |       | |     | |   | |__   | |     | |     | \  / |
   | |       | |     | |   |  __|  | |     | |     | |\/| |
   | |____  _| |_    | |   | |____ | |____ | |____ | |  | |
   |______||_____|   |_|   |______||______||______||_|  |_|"""


def banner_for_encoding(encoding: str | None) -> str:
    """Return the banner an output stream with this encoding can write."""
    if encoding is None:
        return LITELLM_BANNER
    try:
        LITELLM_BANNER.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return LITELLM_BANNER_ASCII
    return LITELLM_BANNER
