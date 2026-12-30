"""Put kept copies of feeds (folders, zips or numbered zip parts) back into a GTFS folder."""
from __future__ import annotations

import zipfile
from collections.abc import Callable
from pathlib import Path


def restore_feeds(source: Path, gtfs: Path, link_tree: Callable[[Path, Path], None]) -> None:
    """Put the feeds kept in ``source`` into ``gtfs``.

    Folders are linked; archives (``<feed>.zip`` or numbered parts ``<feed>.zip.000``) are extracted when ``gtfs/<feed>/`` is missing.

    Args:
        source: Folder of the kept feeds; nothing happens when it does not exist.
        gtfs: Folder of the feeds.
        link_tree: ``(source folder, destination folder)`` -> links every file.
    """
    arch = Path(source)
    if not arch.is_dir():
        return
    for d in sorted(p for p in arch.iterdir() if p.is_dir()):
        link_tree(d, gtfs / d.name)
    names = {p.name.split(".zip")[0] for p in arch.iterdir() if ".zip" in p.name}
    for name in sorted(names):
        if (gtfs / name).is_dir() and any((gtfs / name).iterdir()):
            continue
        parts = sorted(arch.glob(f"{name}.zip.[0-9][0-9][0-9]"))
        zpath = arch / f"{name}.zip"
        tmp = None
        if parts:
            tmp = arch / f".{name}.joined.zip"
            with open(tmp, "wb") as out:
                for p in parts:
                    out.write(p.read_bytes())
            zpath = tmp
        elif not zpath.is_file():
            continue
        flat = _is_flat_feed(zpath)
        with zipfile.ZipFile(zpath) as zf:      # a zip that holds the feed's folder is extracted next to it
            zf.extractall(gtfs / name if flat else gtfs)
        if tmp is not None:
            tmp.unlink()
        print(f"[gtfs] restored {gtfs.parent.name}/{name} from {arch}", flush=True)


def _is_flat_feed(zpath: Path) -> bool:
    """Whether the zip has the GTFS files at its root."""
    with zipfile.ZipFile(zpath) as zf:
        return any(n == "routes.txt" or n == "stops.txt" for n in zf.namelist())
