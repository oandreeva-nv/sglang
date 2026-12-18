from __future__ import annotations

import ctypes
import ctypes.util
import json
import logging
import math
import mmap
import os
import resource
import socket
import time
from collections import Counter, deque

logger = logging.getLogger(__name__)

_PIN_DRAM_CHUNK_BYTES = 4 << 30
_LIBC = None


def _get_libc():
    global _LIBC
    if _LIBC is None:
        lib = ctypes.CDLL(
            ctypes.util.find_library("c") or "libc.so.6", use_errno=True
        )
        lib.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.mlock.restype = ctypes.c_int
        lib.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.munlock.restype = ctypes.c_int
        _LIBC = lib
    return _LIBC


def _cuda_runtime():
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch.cuda.cudart()


def _unpin_host_ranges(cudart, ranges: list[tuple[int, int]]) -> None:
    for ptr, size in reversed(ranges):
        err = cudart.cudaHostUnregister(ptr)
        rc = int(err)
        if rc != 0:
            logger.warning(
                "cudaHostUnregister failed (rc=%d, %s) for ptr=%#x size=%d",
                rc,
                cudart.cudaGetErrorString(err),
                ptr,
                size,
            )


def _pin_host_buffer(
    cudart, address: int, length: int, slot_size: int
) -> list[tuple[int, int]]:
    if length <= 0:
        return []
    if length <= _PIN_DRAM_CHUNK_BYTES:
        chunk_bytes = length
    else:
        alignment = math.lcm(max(slot_size, 1), mmap.PAGESIZE)
        if alignment > _PIN_DRAM_CHUNK_BYTES:
            chunk_bytes = alignment
        else:
            chunk_bytes = (_PIN_DRAM_CHUNK_BYTES // alignment) * alignment
    registered: list[tuple[int, int]] = []
    try:
        offset = 0
        while offset < length:
            chunk_len = min(chunk_bytes, length - offset)
            ptr = address + offset
            err = cudart.cudaHostRegister(ptr, chunk_len, 0)
            rc = int(err)
            if rc != 0:
                raise RuntimeError(
                    f"cudaHostRegister failed (rc={rc}, "
                    f"{cudart.cudaGetErrorString(err)}) at offset={offset} "
                    f"size={chunk_len} total={length}"
                )
            registered.append((ptr, chunk_len))
            offset += chunk_len
    except Exception:
        _unpin_host_ranges(cudart, registered)
        raise
    return registered


def _try_mlock(address: int, length: int) -> bool:
    if length <= 0:
        return False
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if soft != resource.RLIM_INFINITY and (
            hard == resource.RLIM_INFINITY or soft < hard
        ):
            resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))
    except (OSError, ValueError):
        pass
    rc = _get_libc().mlock(ctypes.c_void_p(address), ctypes.c_size_t(length))
    if rc != 0:
        err = ctypes.get_errno()
        logger.warning(
            "KVCR DRAM mlock of %.2f GiB at %#x failed (errno=%d, %s); "
            "buffer stays CUDA-pinned but unlocked",
            length / (1 << 30),
            address,
            err,
            os.strerror(err),
        )
        return False
    return True


def _try_munlock(address: int, length: int) -> None:
    if length <= 0:
        return
    rc = _get_libc().munlock(ctypes.c_void_p(address), ctypes.c_size_t(length))
    if rc != 0:
        err = ctypes.get_errno()
        logger.warning(
            "KVCR DRAM munlock at %#x size=%d failed (errno=%d, %s)",
            address,
            length,
            err,
            os.strerror(err),
        )


class _TelemetryStats:
    """Bounded interval aggregates recorded on the KVCR API owner thread."""

    def __init__(self):
        self.counters = Counter()
        self.gauges = {}
        self.histograms = {}

    def increase_counter(self, name, value, labelvalues=()):
        self.counters[name, labelvalues] += value

    def set_gauge(self, name, value, labelvalues=()):
        self.gauges[name, labelvalues] = value

    def observe_histogram(self, name, value, labelvalues=()):
        key = name, labelvalues
        count, total, maximum = self.histograms.get(key, (0, 0, value))
        self.histograms[key] = count + 1, total + value, max(maximum, value)

    def is_empty(self):
        return not (self.counters or self.gauges or self.histograms)

    def reduce(self):
        values = {
            f"{name}[{','.join(labels)}].{kind}": value
            for kind, metrics in (("counter", self.counters), ("gauge", self.gauges))
            for (name, labels), value in metrics.items()
        }
        for (name, labels), summary in self.histograms.items():
            for kind, value in zip(("count", "sum", "max"), summary):
                values[f"{name}[{','.join(labels)}].{kind}"] = value
        return values


class KVCRRuntime:
    """KVCR resources constructed, polled, and closed by the linker owner thread."""

    def __init__(self, layout, options: dict, *, rank: int, on_completed=None):
        defaults = {
            "dram_size_gb": 1,
            "kvcr_service_socket_path": "/run/kvcr/memory.sock",
            "guard_index": 0,
            "compatibility_digest": layout.namespace,
            "control_host": "0.0.0.0",
            "advertise_host": None,
            "control_port": 19500,
            "nixl_port": 20500,
            "operation_timeout_ms": 1000,
            "abandon_timeout_ms": 5000,
            "startup_timeout_seconds": None,
            "enable_telemetry": False,
            "trailing_capacity_divisor": 1,
            "pin_dram": True,
        }
        unknown = options.keys() - defaults.keys()
        if unknown:
            raise ValueError(f"Unknown KVCR options: {sorted(unknown)}")
        config = defaults | options
        if type(rank) is not int or rank < 0:
            raise ValueError("KVCR rank must be a nonnegative integer")
        if type(config["enable_telemetry"]) is not bool:
            raise ValueError("KVCR enable_telemetry must be a boolean")
        if type(config["pin_dram"]) is not bool:
            raise ValueError("KVCR pin_dram must be a boolean")
        guard_socket = config["kvcr_service_socket_path"]
        if guard_socket is not None and (
            not isinstance(guard_socket, str) or not guard_socket
        ):
            raise ValueError("KVCR kvcr_service_socket_path must be a path or null")
        if type(config["guard_index"]) is not int or config["guard_index"] < 0:
            raise ValueError("KVCR guard_index must be a nonnegative integer")
        if (
            not isinstance(config["compatibility_digest"], str)
            or not config["compatibility_digest"]
        ):
            raise ValueError("KVCR compatibility_digest must be a nonempty string")
        size_gb = config["dram_size_gb"]
        if (
            isinstance(size_gb, bool)
            or not isinstance(size_gb, (int, float))
            or not math.isfinite(size_gb)
            or size_gb <= 0
        ):
            raise ValueError("KVCR dram_size_gb must be finite and positive")
        divisor = config["trailing_capacity_divisor"]
        if type(divisor) is not int or divisor < 1:
            raise ValueError(
                "KVCR trailing_capacity_divisor must be a positive integer"
            )
        full_bytes = sum(
            size * (layout.pool_counts[name] - layout.trailing_counts[name])
            for name, size in layout.pool_layouts
        )
        trailing_bytes = sum(
            size * layout.trailing_counts[name] for name, size in layout.pool_layouts
        )
        capacity = int(size_gb * (1 << 30))
        if capacity < full_bytes + trailing_bytes:
            raise ValueError("KVCR DRAM capacity must fit at least one complete page")
        page_count = capacity * divisor // (full_bytes * divisor + trailing_bytes)
        if full_bytes:
            # Even a large divisor must leave room for one full trailing page.
            page_count = min(page_count, (capacity - trailing_bytes) // full_bytes)
        trailing_pages = max(1, page_count // divisor)
        for name in ("control_port", "nixl_port"):
            port = config[name]
            if type(port) is not int or not 1 <= port + rank <= 65535:
                raise ValueError(f"KVCR {name} plus rank must be in [1, 65535]")
            config[name] += rank
        if config["control_port"] == config["nixl_port"]:
            raise ValueError("KVCR control_port and nixl_port must differ")
        for name in ("operation_timeout_ms", "abandon_timeout_ms"):
            if type(config[name]) is not int or config[name] <= 0:
                raise ValueError(f"KVCR {name} must be a positive integer")
        if config["abandon_timeout_ms"] < 2 * config["operation_timeout_ms"]:
            raise ValueError(
                "KVCR abandon_timeout_ms must be at least twice operation_timeout_ms"
            )
        if config["advertise_host"] is None:
            config["advertise_host"] = socket.gethostbyname(socket.gethostname())
        for name in ("control_host", "advertise_host"):
            if not isinstance(config[name], str) or not config[name]:
                raise ValueError(f"KVCR {name} must be a nonempty host")

        from kvcr import KVCR, KVCRBindings, KVCRSocketError, ZmqPeerControlChannel
        from kvcr.config import (
            KVCRBackendConfigs,
            KVCRConfig,
            KVCRGuardConfig,
            LocalDramOptions,
            RemoteFWDramOptions,
        )
        from kvcr.types import CacheTier, KVCRStartupError

        self._layout = layout
        self._rank = rank
        self._telemetry_enabled = config["enable_telemetry"]
        self._last_stats_log = time.monotonic()
        self.events = deque()
        self.removals = {}
        self._buffers = []
        self._pinned_ranges: list[tuple[int, int]] = []
        self._mlocked_ranges: list[tuple[int, int]] = []
        self._cudart = None
        self.client = None
        self.process_local = False

        def inventory(event):
            if event.tier is CacheTier.LOCAL_G2:
                for key in event.keys:
                    decoded = layout.decode_key(key)
                    if decoded is not None:
                        if event.removed:
                            self.removals[key] = decoded[1]
                        else:
                            self.removals.pop(key, None)

        try:
            kvcr_config = KVCRConfig(
                nixl_agent_name=layout.endpoint_name,
                pool_layouts=layout.pool_layouts,
                nixl_listen_port=config["nixl_port"],
                operation_timeout_ms=config["operation_timeout_ms"],
                abandon_timeout_ms=config["abandon_timeout_ms"],
                startup_timeout_seconds=config["startup_timeout_seconds"],
                enable_telemetry=self._telemetry_enabled,
            )
            control = ZmqPeerControlChannel(
                config["control_host"], config["control_port"], config["advertise_host"]
            )
            self.control_endpoint = control.endpoint
            binding_kwargs = {
                "framework_control": control,
                "key_adapter": self,
                "inventory_sink": inventory,
                "on_resilience_event": self.events.append,
                "stats_factory": _TelemetryStats if self._telemetry_enabled else None,
            }
            if on_completed is not None and "on_completed" in KVCRBindings.__struct_fields__:
                binding_kwargs["on_completed"] = on_completed
            bindings = KVCRBindings(**binding_kwargs)
            if guard_socket is not None:
                guard = KVCRGuardConfig(
                    kvcr_service_socket_path=guard_socket,
                    guard_index=config["guard_index"] + rank,
                    compatibility_digest=config["compatibility_digest"],
                )
                logger.info(
                    "KVCR Guard: %s, pool layouts: %s", guard, layout.pool_layouts
                )
                try:
                    self.client = KVCR(
                        kvcr_config,
                        bindings,
                        KVCRBackendConfigs(
                            framework_regions=layout.registrations,
                            local_dram=None,
                            remote_fw_dram=RemoteFWDramOptions(
                                opportunistic_query=False
                            ),
                        ),
                        guard,
                    )
                    return
                except KVCRSocketError as error:
                    # A lost claim reply can leave a live lease; only retry before connect.
                    if not isinstance(
                        error.__cause__, (FileNotFoundError, ConnectionRefusedError)
                    ):
                        raise
                    logger.warning("%s; using in-process KVCR DRAM", error)
            pools = []
            cudart = _cuda_runtime() if config["pin_dram"] else None
            self._cudart = cudart
            pin_start = time.monotonic()
            pinned_bytes = 0
            for name, size in layout.pool_layouts:
                length = (
                    page_count
                    * (layout.pool_counts[name] - layout.trailing_counts[name])
                    + trailing_pages * layout.trailing_counts[name]
                ) * size
                buffer = mmap.mmap(-1, length)
                self._buffers.append(buffer)
                if hasattr(buffer, "madvise"):
                    if hasattr(mmap, "MADV_DONTFORK"):
                        try:
                            buffer.madvise(mmap.MADV_DONTFORK)
                        except OSError:
                            pass
                    if hasattr(mmap, "MADV_HUGEPAGE"):
                        try:
                            buffer.madvise(mmap.MADV_HUGEPAGE)
                        except OSError:
                            pass
                address = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
                if cudart is not None:
                    self._pinned_ranges.extend(
                        _pin_host_buffer(cudart, address, length, size)
                    )
                    pinned_bytes += length
                    if _try_mlock(address, length):
                        self._mlocked_ranges.append((address, length))
                pools.append((name, address, length))
            if cudart is not None and pinned_bytes:
                logger.info(
                    "KVCR DRAM rank=%d pinned %.2f GiB across %d pool(s) "
                    "(%d CUDA registration chunks, %d mlocked) in %.2f s",
                    rank,
                    pinned_bytes / (1 << 30),
                    len(pools),
                    len(self._pinned_ranges),
                    len(self._mlocked_ranges),
                    time.monotonic() - pin_start,
                )
            self.client = KVCR(
                kvcr_config,
                bindings,
                KVCRBackendConfigs(
                    framework_regions=layout.registrations,
                    local_dram=LocalDramOptions(pools),
                    remote_fw_dram=RemoteFWDramOptions(opportunistic_query=False),
                ),
            )
            self.process_local = True
        except BaseException as error:
            if isinstance(error, KVCRStartupError) or not isinstance(error, Exception):
                # The owner retains this error until process exit; native work may survive.
                error.kvcr_runtime = self
            else:
                self._close_buffers()
            raise

    def encode_to_framework(self, key: bytes) -> bytes:
        return key

    def decode_from_framework(self, framework_key: object) -> bytes:
        if not isinstance(framework_key, bytes):
            raise TypeError("KVCR keys must be encoded layout keys")
        return framework_key

    def encode_to_router(self, key: bytes) -> int:
        decoded = self._layout.decode_key(key)
        if decoded is None:
            raise ValueError("Unknown KVCR layout key")
        return int(decoded[1][:16], 16)

    def decode_from_router(self, router_key: int | bytes) -> bytes:
        # A router hash names a page across all pools, so it has no single key.
        raise NotImplementedError("no single KVCR key per router hash")

    def log_stats(self, *, force=False):
        if not self._telemetry_enabled:
            return
        now = time.monotonic()
        elapsed = now - self._last_stats_log
        if not force and elapsed < 5:
            return
        self._last_stats_log = now
        try:
            stats = self.client.get_stats()
            if stats is not None and not stats.is_empty():
                logger.info(
                    "KVCR telemetry rank=%d interval_s=%.6f stats=%s",
                    self._rank,
                    elapsed,
                    json.dumps(stats.reduce(), sort_keys=True),
                )
        except Exception:
            # Optional diagnostics must not prevent transfer progress or shutdown.
            self._telemetry_enabled = False
            logger.warning(
                "KVCR telemetry logging disabled after failure", exc_info=True
            )

    def close(self) -> None:
        if self.client is None:
            raise RuntimeError("KVCR startup did not establish safe resource ownership")
        self.log_stats(force=True)
        self.client.close()
        self._close_buffers()

    def _close_buffers(self) -> None:
        if self._cudart is not None and self._pinned_ranges:
            _unpin_host_ranges(self._cudart, self._pinned_ranges)
            self._pinned_ranges.clear()
        while self._mlocked_ranges:
            address, length = self._mlocked_ranges.pop()
            _try_munlock(address, length)
        while self._buffers:
            self._buffers[-1].close()
            self._buffers.pop()
