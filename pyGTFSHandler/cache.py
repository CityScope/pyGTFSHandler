"""Cache-folder resolution for pyGTFSHandler (never CWD-relative): a folder of the cache root shared by all the packages (``geohierarchy.cache``)."""

from pathlib import Path
from typing import Optional, Union

from geohierarchy.cache import package_cache_dir, set_cache_root


def set_cache_dir(path: Union[str, Path]) -> Path:
    """Use ``path`` as the whole cache folder of pyGTFSHandler in this process and the processes it starts (beats the environment variables and the shared root).

    Args:
        path: The folder (created when it is first written to).

    Returns:
        The resolved folder.
    """
    return set_cache_root(path, package="pygtfshandler")


def get_cache_dir(namespace: str = "", cache_dir: Optional[Union[str, Path]] = None, create: bool = True) -> Path:
    """A pyGTFSHandler cache folder: ``cache_dir`` as given, else ``<cache root>/pygtfshandler/<namespace>``.

    Order: ``set_cache_dir`` / ``geohierarchy.set_cache_root`` in the program, then ``$PYGTFSHANDLER_CACHE_DIR``, then ``$PTLOS_CACHE_DIR``, then a temporary folder.

    Args:
        namespace: Sub-folder of ``pygtfshandler`` in the cache root.
        cache_dir: Explicit folder; returned as is.
        create: Create the folder if missing.

    Returns:
        The cache folder.
    """
    return package_cache_dir("pygtfshandler", "PYGTFSHANDLER_CACHE_DIR", namespace, cache_dir, create)
