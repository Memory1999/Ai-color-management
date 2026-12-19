"""Background renderer for the sharp overlay and the dot loupe.

The main window used to rasterise the visible crop and run the whole ink
pipeline on the GUI thread on every wheel step and mouse move. That made
zooming stutter. This module runs the pure numeric part in a worker thread and
delivers an RGB array back to the GUI thread. A request token lets the caller
drop results that arrived after a newer request, and a small LRU cache avoids
recomputing the same crop when the pointer rests on one spot.

Workers only touch numpy / Pillow / lcms and return ``np.ndarray``. They never
construct QPixmap or read a widget, so the Qt objects stay on the GUI thread.
"""

from __future__ import annotations

import hashlib
import traceback
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from moheng.engine.pipeline import apply_pipeline
from moheng.engine.preview import composite_rgb, separation_view, tac_heatmap_rgb
from moheng.engine.screen import simulate_halftone
from moheng.io.load import load_page
from moheng.io.resample import resample_working
from moheng.model import WorkingImage

# A 200x200 loupe is tiny but a full-viewport sharp crop can be several MB.
# Counting entries let a handful of big crops exceed 400 MB. Bound by bytes.
_CACHE_BYTES = 256 * 1024 * 1024
_DIGEST_KEYS = (
    "convert",
    "intent",
    "black_point_compensation",
    "source_profile",
    "dest_profile",
    "reseparate",
    "curves",
    "tvi",
    "gcr_strength",
    "gcr_black_start",
    "gcr_black_width",
    "tac_limit",
    "use_gray_axis",
    "screen_lpi",
    "screen_dot",
    "screen_angles",
    "trap_mm",
    "trap_direction",
    "trap_channels",
)


def _hash_value(value) -> str:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return hashlib.sha256(bytes(value)).hexdigest()[:16]
    try:
        return hashlib.sha256(repr(value).encode("utf-8", "replace")).hexdigest()[:16]
    except Exception:
        return "?"


def params_digest(params: dict | None) -> str:
    """Stable short digest of the settings that can change the rendered crop."""

    if not params:
        return "default"
    parts = [_hash_value(params.get(key)) for key in _DIGEST_KEYS]
    return hashlib.sha256("|".join(parts).encode("ascii")).hexdigest()[:16]


def cache_key(spec: "CropSpec") -> tuple:
    fractions = tuple(round(float(value), 5) for value in spec.fractions)
    return (
        spec.doc_path,
        int(spec.page_index),
        fractions,
        round(float(spec.dpi), 1),
        spec.view_mode,
        spec.view_index,
        params_digest(spec.params),
        spec.proof_digest,
        spec.angles_digest,
    )


def predicted_names(image: WorkingImage, params: dict | None) -> list[str]:
    """Channel names after conversion, without reading any widget."""

    convert = True
    if params is not None:
        convert = bool(params.get("convert", True))
    mode = (image.color_mode or "").lower()
    if mode == "gray":
        return ["C", "M", "Y", "K"]
    if mode == "rgb" and convert:
        return ["C", "M", "Y", "K"]
    names = [str(name) for name in (image.channel_names or [])]
    if names:
        return names
    if mode == "cmyk":
        return ["C", "M", "Y", "K"]
    if mode == "rgb":
        return ["R", "G", "B"]
    return ["Gray"]


def result_names(image: WorkingImage, channels, info, params: dict | None) -> list[str]:
    """Same name resolution as the main window, as a pure function."""

    if isinstance(info, dict):
        names = info.get("channel_names")
        if names is not None and len(list(names)) == int(channels.shape[-1]):
            return [str(name) for name in names]
    count = int(channels.shape[-1])
    predicted = predicted_names(image, params)
    if len(predicted) == count:
        return list(predicted)
    mode = (image.color_mode or "").lower()
    if count >= 4 and mode in {"rgb", "gray"}:
        names = ["C", "M", "Y", "K"]
    elif mode == "cmyk":
        names = [str(name) for name in image.channel_names]
    else:
        names = []
    if len(names) >= count:
        return names[:count]
    while len(names) < count:
        names.append(f"专色 {len(names) - 3}")
    return names


def angles_for(names, params: dict | None) -> dict[str, float]:
    """Screen angles for the crop, from the already-captured parameters."""

    stored = {}
    if params is not None:
        stored = params.get("screen_angles") or {}
    angles: dict[str, float] = {}
    for name in names:
        if name in stored:
            try:
                angles[name] = float(stored[name])
                continue
            except (TypeError, ValueError):
                pass
        angles[name] = 45.0
    return angles


@dataclass
class CropSpec:
    """Immutable snapshot handed to a worker. Native images are read-only."""

    doc_path: str
    doc_kind: str
    page_index: int
    native: WorkingImage | None
    params: dict
    fractions: tuple[float, float, float, float]
    dpi: float
    view_mode: str
    view_index: int | None
    proof_kwargs: dict
    spot_colors: dict
    angles: dict
    screen_dpi: float | None
    # Digests let the cache stay valid without hashing large arrays twice.
    proof_digest: str = ""
    angles_digest: str = ""


def render_crop(spec: CropSpec) -> tuple[np.ndarray, list[str], bool]:
    """Rasterise a page fraction, run the pipeline, and compose to RGB.

    Returns ``(rgb, names, magnified)``. This is the pure counterpart of the
    main window's ``_render_source_crop`` plus ``_compose_rgb``.
    """

    fractions = tuple(float(value) for value in spec.fractions)
    dpi = float(spec.dpi)
    kind = (spec.doc_kind or "").lower()
    if kind == "pdf":
        image = load_page(
            spec.doc_path,
            page_index=int(spec.page_index),
            dpi=dpi,
            crop=fractions,
        )
        source = image
    else:
        source_spec = spec.native
        if source_spec is None:
            raise ValueError("没有可用的源图像")
        source = resample_working(source_spec, dpi, fractions)
    channels, info = apply_pipeline(
        source.channels,
        list(source.channel_names),
        source.color_mode,
        spec.params,
    )
    names = result_names(source, channels, info, spec.params)
    rgb, magnified = compose_crop(spec, channels, names)
    return rgb, names, bool(magnified)


def run_pipeline_job(
    channels: np.ndarray, channel_names: list[str], color_mode: str, params: dict
) -> tuple[np.ndarray, dict]:
    """Run the full ink pipeline on a worker; returns processed channels + info."""

    out, info = apply_pipeline(channels, list(channel_names), color_mode, params)
    return out, info if isinstance(info, dict) else {"notes": [] if info is None else [str(info)]}


def compose_crop(
    spec: CropSpec, channels: np.ndarray, names: list[str]
) -> tuple[np.ndarray, bool]:
    """Compose processed channels to the requested view."""

    params = spec.params or {}
    mode = spec.view_mode
    if mode == "composite":
        return composite_rgb(channels, names, **spec.proof_kwargs), False
    if mode == "separation":
        index = spec.view_index
        if index is None or int(index) < 0 or int(index) >= int(channels.shape[-1]):
            raise ValueError("没有这个通道")
        return separation_view(channels, int(index)), False
    if mode == "tac":
        if int(channels.shape[-1]) < 4:
            raise ValueError("请先转换为 CMYK")
        limit = float(params.get("tac_limit", 3.2))
        return tac_heatmap_rgb(np.ascontiguousarray(channels[:, :, :4]), tac_limit=limit), False
    if mode == "halftone":
        if int(channels.shape[-1]) < 4:
            raise ValueError("请先转换为 CMYK")
        if spec.screen_dpi is None:
            dpi = float(params.get("screen_plate_dpi") or 2540)
            magnified = False
        else:
            dpi = float(spec.screen_dpi)
            magnified = False
        rgb = simulate_halftone(
            channels,
            float(params.get("screen_lpi") or 150.0),
            dpi,
            angles_for(names, params),
            str(params.get("screen_dot") or "round-square"),
            names,
            downsample=spec.screen_dpi is None,
            spot_colors=spec.spot_colors,
            modulation=str(params.get("screen_modulation") or "am"),
        )
        return rgb, magnified
    raise ValueError("未知视图")


class _WorkerSignals(QObject):
    done = Signal(str, int, object, object, bool)
    failed = Signal(str, int, str)
    job_done = Signal(int, object, object)
    result = Signal(int, object)


class _RenderTask(QRunnable):
    def __init__(self, kind: str, token: int, spec: CropSpec, signals: _WorkerSignals, is_current) -> None:
        super().__init__()
        self.kind = kind
        self.token = token
        self.spec = spec
        self.signals = signals
        self._is_current = is_current

    def run(self) -> None:  # pragma: no cover - exercised in GUI smoke tests
        # Drop superseded work before it burns CPU. During a drag many renders
        # are queued; without this check all of them still run and only their
        # results are discarded at the end.
        if not self._is_current(self.kind, self.token):
            return
        try:
            rgb, names, magnified = render_crop(self.spec)
        except Exception as exc:
            self.signals.failed.emit(self.kind, self.token, str(exc))
            return
        self.signals.done.emit(self.kind, self.token, rgb, names, bool(magnified))


class _JobTask(QRunnable):
    """Run a pipeline job that returns (channels, info) to the GUI thread."""

    def __init__(self, token: int, fn, signals, is_current) -> None:
        super().__init__()
        self.token = token
        self._fn = fn
        self.signals = signals
        self._is_current = is_current

    def run(self) -> None:  # pragma: no cover - exercised in GUI smoke tests
        if not self._is_current("proxy", self.token):
            return
        try:
            channels, info = self._fn()
        except Exception as exc:
            self.signals.failed.emit("proxy", self.token, str(exc))
            return
        self.signals.job_done.emit(self.token, channels, info)


class _CallableTask(QRunnable):
    """Run an arbitrary callable and emit its result on the GUI thread."""

    def __init__(self, token: int, fn, signals, is_current) -> None:
        super().__init__()
        self.token = token
        self._fn = fn
        self.signals = signals
        self._is_current = is_current

    def run(self) -> None:  # pragma: no cover - exercised in GUI smoke tests
        if not self._is_current("generic", self.token):
            return
        try:
            result = self._fn()
        except Exception as exc:
            self.signals.failed.emit("generic", self.token, str(exc))
            return
        self.signals.result.emit(self.token, result)


class RenderManager(QObject):
    """Dispatch crop renders to a small thread pool and cache RGB results."""

    done = Signal(str, int, object, object, bool)
    failed = Signal(str, int, str)
    # Generic pipeline job: (token, channels, info)
    job_done = Signal(int, object, object)
    # Generic callable result: (token, arbitrary object)
    result = Signal(int, object)

    def __init__(self, parent=None, max_threads: int = 2) -> None:
        super().__init__(parent)
        self._signals = _WorkerSignals(self)
        self._signals.done.connect(self._on_done)
        self._signals.failed.connect(self._on_failed)
        self._signals.job_done.connect(self._on_job_done)
        self._signals.result.connect(self._on_result)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max(1, int(max_threads)))
        self._tokens: dict[str, int] = {}
        self._cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._pending_keys: dict[tuple[str, int], tuple] = {}
        self._cache_bytes = 0
        self._lock = Lock()

    def token(self, kind: str) -> int:
        with self._lock:
            return int(self._tokens.get(kind, 0))

    def _is_current(self, kind: str, token: int) -> bool:
        with self._lock:
            return token == int(self._tokens.get(kind, 0))

    def submit(self, kind: str, spec: CropSpec) -> int:
        """Start a render and return its token; older tokens become stale."""

        with self._lock:
            token = int(self._tokens.get(kind, 0)) + 1
            self._tokens[kind] = token
        key = cache_key(spec)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            rgb, names, magnified = cached
            self.done.emit(kind, token, rgb, names, bool(magnified))
            return token
        with self._lock:
            self._pending_keys[(kind, token)] = key
        self._pool.start(_RenderTask(kind, token, spec, self._signals, self._is_current))
        return token

    def submit_job(self, fn) -> int:
        """Run an arbitrary pipeline callable off the GUI thread.

        Returns a token; only the latest job's result is delivered.
        """

        with self._lock:
            token = int(self._tokens.get("proxy", 0)) + 1
            self._tokens["proxy"] = token
        self._pool.start(_JobTask(token, fn, self._signals, self._is_current))
        return token

    def submit_callable(self, fn) -> int:
        """Run ``fn`` off the GUI thread; its return value arrives via ``result``."""

        with self._lock:
            token = int(self._tokens.get("generic", 0)) + 1
            self._tokens["generic"] = token
        self._pool.start(_CallableTask(token, fn, self._signals, self._is_current))
        return token

    def _on_result(self, token: int, result) -> None:
        with self._lock:
            current = token == int(self._tokens.get("generic", 0))
        if current:
            self.result.emit(token, result)

    def _on_job_done(self, token: int, channels, info) -> None:
        with self._lock:
            current = token == int(self._tokens.get("proxy", 0))
        if not current:
            return
        self.job_done.emit(token, channels, info)

    def invalidate(self, kind: str | None = None) -> None:
        """Advance the token without rendering, so in-flight work is discarded."""

        with self._lock:
            if kind is None:
                for name in ("sharp", "loupe", "proxy", "generic"):
                    self._tokens[name] = int(self._tokens.get(name, 0)) + 1
            else:
                self._tokens[kind] = int(self._tokens.get(kind, 0)) + 1
            # A superseded task can never deliver now; drop its pending key so
            # the map does not grow during a long drag.
            stale = [k for k in self._pending_keys if kind is None or k[0] == kind]
            for k in stale:
                self._pending_keys.pop(k, None)

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0

    def wait(self, msecs: int = 2000) -> None:
        self._pool.waitForDone(msecs)

    def _remember(self, key: tuple, result: tuple) -> None:
        rgb = result[0]
        size = int(getattr(rgb, "nbytes", 0))
        if size > _CACHE_BYTES:
            return  # a single oversized crop would evict everything else
        self._cache[key] = result
        self._cache.move_to_end(key)
        self._cache_bytes += size
        while self._cache_bytes > _CACHE_BYTES and self._cache:
            _old_key, old = self._cache.popitem(last=False)
            self._cache_bytes -= int(getattr(old[0], "nbytes", 0))

    def _on_done(self, kind: str, token: int, rgb, names, magnified: bool) -> None:
        with self._lock:
            key = self._pending_keys.pop((kind, token), None)
            current = token == int(self._tokens.get(kind, 0))
        if not current:
            return
        if key is not None:
            self._remember(key, (rgb, names, bool(magnified)))
        self.done.emit(kind, token, rgb, names, bool(magnified))

    def _on_failed(self, kind: str, token: int, message: str) -> None:
        with self._lock:
            self._pending_keys.pop((kind, token), None)
            current = token == int(self._tokens.get(kind, 0))
        if not current:
            return
        self.failed.emit(kind, token, message)
