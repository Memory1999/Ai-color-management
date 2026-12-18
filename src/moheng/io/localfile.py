"""Make a user-selected file readable, including iCloud placeholders."""

from __future__ import annotations

import errno
import os
import time

# stat.SF_DATALESS — file provider has the name, not the bytes.
_SF_DATALESS = 0x40000000
_DOWNLOAD_HINT = (
    "这个文件还在 iCloud 上，电脑里还没有内容，所以无法读取。"
    "请在访达里找到该文件，点云朵下载图标，等下载完成后再打开。"
)


def needs_download(path: str) -> bool:
    """True when the file is an iCloud placeholder that cannot be read yet."""

    path = os.fspath(path)
    if _can_read(path):
        return False
    return _needs_download(path, _open_error(path))


def ensure_readable(path: str, timeout: float = 30.0) -> str:
    """Return an absolute path whose bytes can be read.

    iCloud Drive files on the Desktop are often dataless. A plain ``open``
    then raises ``OSError: [Errno 11] Resource deadlock avoided``. Ask the
    system to download the item and wait until the bytes are actually there.
    """

    path = os.path.abspath(os.fspath(path))
    if _can_read(path):
        return path
    error = _open_error(path)
    if not _needs_download(path, error):
        if error is not None:
            raise error
        raise FileNotFoundError(path)
    _request_download(path)
    deadline = time.monotonic() + max(0.0, float(timeout))
    while time.monotonic() < deadline:
        _pump(0.4)
        if _can_read(path):
            return path
    raise RuntimeError(_DOWNLOAD_HINT)


def _can_read(path: str) -> bool:
    try:
        with open(path, "rb") as handle:
            handle.read(1)
    except OSError:
        return False
    return True


def _open_error(path: str) -> OSError | None:
    try:
        with open(path, "rb") as handle:
            handle.read(1)
    except OSError as exc:
        return exc
    return None


def _needs_download(path: str, error: OSError | None) -> bool:
    if _is_dataless(path):
        return True
    if error is None or error.errno is None:
        return False
    return error.errno in {errno.EDEADLK, errno.EAGAIN, 11}


def _is_dataless(path: str) -> bool:
    try:
        flags = getattr(os.stat(path), "st_flags", 0)
    except OSError:
        return False
    return bool(flags & _SF_DATALESS)


def _request_download(path: str) -> None:
    try:
        from Foundation import NSFileManager, NSURL
    except Exception:
        return
    url = NSURL.fileURLWithPath_(path)
    try:
        NSFileManager.defaultManager().startDownloadingUbiquitousItemAtURL_error_(url, None)
    except Exception:
        return


def _pump(seconds: float) -> None:
    try:
        from Foundation import NSDate, NSRunLoop

        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(float(seconds)))
    except Exception:
        time.sleep(seconds)
