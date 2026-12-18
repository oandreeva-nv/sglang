"""Layer-wise direct delivery through a single KVCR API owner."""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import logging
import socket
import threading
import time
import uuid
from collections import Counter, deque
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from queue import Empty, Queue

import msgspec
import torch

from sglang.srt.disaggregation.kv_events import StorageMedium
from sglang.srt.managers.kv_hints import decode_kv_hints_envelope
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.storage.kvcr.device_layout import KVCRLayout
from sglang.srt.mem_cache.storage.kvcr.endpoints import rank_endpoint
from sglang.srt.mem_cache.storage.kvcr.runtime import KVCRRuntime
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    TransferReady,
    UnifiedCacheLinker,
)
from sglang.srt.runtime_context import get_memory, get_model, get_parallel, get_stream
from sglang.srt.utils import freeze_gc

logger = logging.getLogger(__name__)

# Bound admission work and DMA per native deposit, independently of model page
# geometry. A key's complete set of pieces must stay in one deposit.
_MAX_DEPOSIT_BYTES = 512 << 20
_MAX_DEPOSIT_DESCRIPTORS = 4096


@dataclass
class _Load:
    rid: str
    scope: str | None
    transfers: tuple
    claims: list = field(default_factory=list)
    # Split loading: the plan compared across ranks, and device slots per pool.
    plan: tuple = ()
    slots: dict = field(default_factory=dict)
    done: bool = False
    error: BaseException | None = None


@dataclass
class _Batch:
    index: int
    loads: tuple[_Load, ...]
    ready: TransferReady | None
    work: object
    remaining: list[int]
    active: int = 0
    exhausted: bool = False
    error: BaseException | None = None
    started: float = field(default_factory=time.perf_counter)
    completion: Future = field(default_factory=Future)
    # Split loading: recorded on the forward stream after the last layer's gather.
    gather_pending: bool = False
    gather_done: object = None


@dataclass
class _Offload:
    transfers: tuple
    ready: TransferReady | None
    dependencies: tuple[_Load, ...]
    keys: set[bytes]
    work: object = None
    active: int = 0
    exhausted: bool = False
    success: bool = True


@dataclass
class _Confirm:
    claims: dict
    active: int = 0


@dataclass(frozen=True)
class _UniformWork:
    labels: tuple[str, ...]
    keys: tuple[bytes, ...]
    elem_indices: object
    key_set: frozenset[bytes]


@dataclass
class _Operation:
    owner: _Batch | _Offload | _Confirm
    keys: set[bytes] | frozenset[bytes]
    layers: tuple[int, ...] = ()
    result: object = None
    remote_probe: bool = False


# Claim placeholder for a page confirmed on a peer but not copied: the load
# delivers it from the peer straight into device slots.
_REMOTE = object()
_WAKE = object()

# Owner wait while every batch has landed and only awaits its forward's last
# gather; the forward posts _finish_gather, which wakes the owner earlier.
_FORWARD_WAIT_SECONDS = 0.02
# Deliveries in flight per owner, and how long the owner blocks on its queue
# between completion polls while they are in flight.
_DELIVERY_WINDOW = 64
_DEFAULT_LOAD_LAYER_GROUP = 4
_ACTIVE_WAIT_SECONDS = 0.001
_IDLE_WAIT_MIN_SECONDS = 0.001
_IDLE_WAIT_MAX_SECONDS = 0.1


class _SplitLayerGather:
    """Each rank reads 1/tp of a load's pages; every layer is all-gathered.

    Rank-replicated pools only. Each page has one owner rank (by page hash);
    the owner reads it through KVCR, then per layer every rank packs its rows,
    all-gathers the packed chunks over NCCL and scatters the others' rows.
    """

    def __init__(self, pool_group, group):
        self.group = group
        self.rank = torch.distributed.get_rank(group)
        self.size = torch.distributed.get_world_size(group)
        self.pools = pool_group.entry_map
        self.buffers = {
            name: [
                [buf.view(torch.uint8).view(buf.shape[0], -1) for buf in component]
                for component in pool.components
            ]
            for name, pool in self.pools.items()
        }
        for name, pool in self.pools.items():
            if pool._row_span != 1:
                raise ValueError(f"Split loading needs one row per page: {name}")
        self.device = next(iter(self.buffers.values()))[0][0].device
        self.staging = torch.empty(0, dtype=torch.uint8, device=self.device)
        self.gathered = torch.empty(0, dtype=torch.uint8, device=self.device)
        # Warm the communicator before serving.
        probe = torch.zeros(self.size, dtype=torch.uint8, device=self.device)
        torch.distributed.all_gather_into_tensor(
            probe, probe[self.rank : self.rank + 1], group=group
        )

    def prepare(self, indices_by_pool, owners_by_pool):
        """Rows per pool, split by owner rank and padded to equal length.

        Built on the host and copied once per pool: splitting on the device
        synchronizes the forward stream once per rank for every pool.
        """
        prepared = {}
        for name, indices in indices_by_pool.items():
            per_rank = [[] for _ in range(self.size)]
            rows = self.pools[name].prepare_locations(indices)
            for row, owner in zip(rows, owners_by_pool[name]):
                per_rank[owner].append(row)
            counts = [len(part) for part in per_rank]
            width = max(counts)
            if width == 0:
                continue
            padded = torch.tensor(
                [
                    part + [part[0] if part else 0] * (width - len(part))
                    for part in per_rank
                ],
                dtype=torch.int64,
            )
            if self.device.type == "cuda":
                padded = padded.pin_memory()
            prepared[name] = (padded.to(self.device, non_blocking=True), counts, width)
        return prepared

    def gather_layer(self, layer_id, prepared):
        # One all-gather per layer: pack every buffer's owned rows back to back.
        parts = []
        for name, (padded, counts, width) in prepared.items():
            layer = self.pools[name].layer_mapping.get(layer_id)
            if layer is None:
                continue
            for buffers in self.buffers[name]:
                for index in (layer,) if isinstance(layer, int) else layer:
                    parts.append((buffers[index], padded, counts, width))
        if parts:
            self._gather(parts)

    def _gather(self, parts):
        sizes = [width * buf.shape[1] for buf, _, _, width in parts]
        need = sum(sizes)
        if self.staging.numel() < need:
            self.staging = torch.empty(need, dtype=torch.uint8, device=self.device)
        if self.gathered.numel() < need * self.size:
            self.gathered = torch.empty(
                need * self.size, dtype=torch.uint8, device=self.device
            )
        offset = 0
        for (buf, padded, _, width), size in zip(parts, sizes):
            mine = self.staging[offset : offset + size].view(width, buf.shape[1])
            torch.index_select(buf, 0, padded[self.rank], out=mine)
            offset += size
        out = self.gathered[: need * self.size]
        torch.distributed.all_gather_into_tensor(
            out, self.staging[:need], group=self.group
        )
        out = out.view(self.size, need)
        offset = 0
        for (buf, padded, counts, width), size in zip(parts, sizes):
            rows = out[:, offset : offset + size].view(self.size, width, buf.shape[1])
            for r in range(self.size):
                if r != self.rank and counts[r]:
                    buf.index_copy_(0, padded[r, : counts[r]], rows[r, : counts[r]])
            offset += size


def _offset_source_ports(hints, offset):
    """Offset the first fetch action in an explicitly homogeneous deployment."""
    for action in hints.get("actions", ()):
        if not isinstance(action, dict) or action.get("action_type") != "kv.fetch":
            continue
        payload = action.get("payload")
        if isinstance(payload, dict):
            endpoint = payload.get("source_control_endpoint")
            endpoint = rank_endpoint(endpoint, offset)
            if endpoint is not None:
                payload["source_control_endpoint"] = endpoint
        break
    return hints


def _is_ready(owner) -> bool:
    """Query a batch's or offload's producer events until they complete."""
    ready = owner.ready
    if ready is not None and not (
        ready.indices_ready.query()
        and (ready.forward_done is None or ready.forward_done.query())
    ):
        return False
    # Completed events stay complete; stop querying them on every owner pass.
    owner.ready = None
    return True


class KVCRDirectLinker(UnifiedCacheLinker):
    local_storage_medium = StorageMedium.CPU
    local_storage_ownership = "kvcr"

    def __init__(
        self,
        server_args,
        params,
        *,
        components,
        extra_config=None,
        forward_stream=None,
        runtime_factory=None,
    ):
        self.forward_stream = forward_stream
        self.pool_group = resolve_hybrid_device_pool_group(
            kvcache=params.token_to_kv_pool_allocator.get_kvcache(),
            page_size=params.page_size,
            params=params,
            components=components,
        )
        if any(entry.dcp_sharded for entry in self.pool_group.entries):
            # Storage keys carry no DCP rank; DCP shards would alias each other.
            raise ValueError("The KVCR linker does not support DCP-sharded pools.")
        self.requires_lookup_confirmation = any(
            entry.indices_from_pool in (PoolName.SWA, PoolName.MAMBA)
            for entry in self.pool_group.entries
        )
        tp_rank, tp_size, rank = 0, get_parallel().tp_size, 0
        if torch.distributed.is_initialized():
            group = params.attn_tp_cache_group or params.tp_cache_group
            tp_rank = torch.distributed.get_rank(group)
            tp_size = torch.distributed.get_world_size(group)
            rank = torch.distributed.get_rank()
        self._tp_rank = tp_rank
        self._tp_size = tp_size
        nnodes = get_parallel().nnodes
        self._remote_hints_supported = params.attn_cp_size == params.pp_size == 1 and (
            tp_size == 1 or self.pool_group.rank_replicated or nnodes == 1
        )
        if not self._remote_hints_supported:
            logger.warning(
                "KVCR remote hints disabled: this layout requires shard-specific "
                "source endpoints. Local DRAM reuse remains available."
            )
        self.layout = KVCRLayout(
            self.pool_group,
            model_name=json.dumps(
                (
                    get_model().model_path,
                    get_model().revision,
                    get_model().quantization,
                    get_model().kv_cache_dtype,
                )
            ),
            endpoint_name=f"sglang-{socket.gethostname()}-{rank}-{uuid.uuid4().hex}",
            tp_rank=tp_rank,
            tp_size=tp_size,
            cp_rank=params.attn_cp_rank,
            cp_size=params.attn_cp_size,
            pp_rank=params.pp_rank,
            pp_size=params.pp_size,
        )
        options = copy.deepcopy(dict(extra_config or {}))
        load_mode = options.pop("load_mode", "layer_wise")
        if load_mode != "layer_wise":
            raise ValueError("The KVCR linker supports only load_mode=layer_wise.")
        self.publishes_kv_events = options.pop("publish_inventory", False)
        if type(self.publishes_kv_events) is not bool:
            raise ValueError("KVCR publish_inventory must be a boolean")
        if (
            self.publishes_kv_events
            and options.get("kvcr_service_socket_path", "/run/kvcr/memory.sock")
            is not None
        ):
            raise ValueError(
                "KVCR linker inventory requires kvcr_service_socket_path=null"
            )
        if self.publishes_kv_events and (
            params.attn_cp_size != 1
            or params.pp_size != 1
            or nnodes != 1
        ):
            raise ValueError("KVCR linker inventory requires single-node CP1/PP1")
        shard = options.pop("shard_replicated", False)
        if type(shard) is not bool:
            raise ValueError("KVCR shard_replicated must be a boolean")
        route_replicated = options.pop("replicated_source_rank_routing", False)
        if type(route_replicated) is not bool:
            raise ValueError("KVCR replicated_source_rank_routing must be a boolean")
        if route_replicated and (
            not self.pool_group.rank_replicated
            or not self._remote_hints_supported
            or nnodes != 1
        ):
            raise ValueError(
                "KVCR replicated_source_rank_routing requires replicated pools "
                "with single-node CP1/PP1 serving"
            )
        if shard and not route_replicated:
            # Each source rank holds only its own pages; without same-rank routing
            # every destination rank would read them from source rank 0.
            raise ValueError(
                "KVCR shard_replicated requires replicated_source_rank_routing=true"
            )
        # Rank-sharded single-node TP>1 always routes rank r to source port + r
        # (homogeneous attention-TP width and consecutive rank-zero base ports).
        # For rank-replicated pools, same-rank port offsetting remains opt-in.
        self._source_rank_offset = (
            tp_rank
            if (
                route_replicated
                or (
                    tp_size > 1
                    and not self.pool_group.rank_replicated
                    and self._remote_hints_supported
                )
            )
            else 0
        )
        full_gc_threshold = options.pop("gc_full_collection_threshold", 1_000_000)
        if type(full_gc_threshold) is not int or full_gc_threshold < 0:
            raise ValueError(
                "KVCR gc_full_collection_threshold must be a non-negative integer"
            )
        self._full_gc_threshold = full_gc_threshold
        load_layer_group = options.pop("load_layer_group", _DEFAULT_LOAD_LAYER_GROUP)
        if type(load_layer_group) is not int or load_layer_group < 1:
            raise ValueError("KVCR load_layer_group must be a positive integer")
        self._load_layer_group = load_layer_group
        load_max_descriptors = options.pop("load_max_descriptors", None)
        if load_max_descriptors is not None and (
            type(load_max_descriptors) is not int or load_max_descriptors < 1
        ):
            raise ValueError("KVCR load_max_descriptors must be a positive integer")
        self._load_max_descriptors = load_max_descriptors
        # TODO(upstream): remove remote_trailing_probe kill-switch once B200
        # hybrid/DSv4 A/B benchmarking confirms 1-hop trailing probe wins.
        remote_trailing_probe = options.pop("remote_trailing_probe", True)
        if type(remote_trailing_probe) is not bool:
            raise ValueError("KVCR remote_trailing_probe must be a boolean")
        self._remote_trailing_probe = remote_trailing_probe
        self._completed_event = threading.Event()
        self._wake_pending = False
        self._make_runtime = lambda: (runtime_factory or KVCRRuntime)(
            self.layout, options, rank=rank, on_completed=self._on_kvcr_completed
        )
        # Rank-replicated pools hold the same bytes on every TP rank: with
        # --enable-linker-mla-dedup each rank reads only the pages it owns and
        # every layer is all-gathered over the TP group.
        self._gather = None
        self._tp_group = params.attn_tp_cache_group or params.tp_cache_group
        self._gather_loads = {}
        if get_memory().enable_linker_mla_dedup:
            if not self.pool_group.rank_replicated:
                raise ValueError(
                    "--enable-linker-mla-dedup requires rank-replicated pools"
                )
            if tp_size > 1:
                from sglang.srt.distributed.parallel_state import (
                    create_custom_parallel_group,
                )

                ranks = torch.distributed.get_process_group_ranks(self._tp_group)
                self._gather = _SplitLayerGather(
                    self.pool_group,
                    create_custom_parallel_group(
                        group_ranks=list(ranks), backend="nccl"
                    ),
                )
        elif shard:
            raise ValueError("KVCR shard_replicated requires --enable-linker-mla-dedup")
        # Each rank also stores only the pages it owns: one copy per TP group.
        self._shard = shard and self._gather is not None
        self.layer_done_counter = LayerWiseLoadCounter(
            self.pool_group.num_layers,
            self._gather_loaded_layers if self._gather is not None else None,
        )
        self.pools = self.pool_group.entry_map
        self._batch_results = {}
        self._commands = Queue()
        self._command_lock = threading.Lock()
        self._completed_loads = Queue()
        self._completed_offloads = Queue()
        self._loads = {}
        self._queued = []
        self._batches = deque()
        self._offloads = deque()
        self._unacknowledged_keys = Counter()
        self._operations = {}
        self._hazards = set()
        self._scopes = {}
        self._request_scopes = {}
        self._lookup_claims = {}
        self._early_fetches = {}
        self._released_scopes = set()
        self._gc_frozen = False
        self._fatal = None
        self._closed = False
        self._runtime = None
        self._idle_wait = _IDLE_WAIT_MIN_SECONDS
        self._started = Future()
        self._thread = threading.Thread(
            target=self._run, name=f"kvcr-owner-{rank}", daemon=True
        )
        self._thread.start()
        self._started.result()
        if self.publishes_kv_events and not self._runtime.process_local:
            self.close()
            raise ValueError("KVCR linker inventory requires process-local storage")

    def get_kv_hint_sources(self):
        if not self.publishes_kv_events or self._tp_rank != 0:
            return []
        parallel = get_parallel()
        rank = parallel.dp_rank or 0
        incarnation = self.layout.endpoint_name.rsplit("-", 1)[-1]
        namespace = self.layout.namespace
        return [
            {
                "dp_rank": rank,
                "capabilities": ["router_hint", "kvcr_inventory"],
                "source_control_endpoint": self._runtime.control_endpoint,
                "cache_owner_id": f"{namespace[:32]}:{namespace[32:]}/{rank:016x}/{incarnation}",
                "inventory_lifetime": "process_local",
                "reset_clears_owner_inventory": True,
                "owner_incarnation_scoped": True,
            }
        ]

    def _on_kvcr_completed(self):
        self._completed_event.set()
        if not self._wake_pending and not self._closed:
            self._wake_pending = True
            self._commands.put((_WAKE, (), None))

    def _call(self, function, *args):
        future = Future()
        with self._command_lock:
            if self._closed:
                raise RuntimeError("KVCR linker is closed")
            self._commands.put((function, args, future))
        return future.result()

    def _run(self):
        try:
            buffer = self.pool_group.entries[0].kv_buffer[0]
            self._prepare_stream = None
            if buffer.is_cuda:
                torch.cuda.set_device(buffer.device)
                self._prepare_stream = get_stream("kvcr_offload_prepare")
            self._runtime = self._make_runtime()
            self._started.set_result(None)
        except BaseException as error:
            self._fatal = error
            self._started.set_exception(error)
            # KVCRStartupError may retain registrations and DMA; this owner
            # keeps the exception, runtime and framework tensors alive.
            if not hasattr(error, "kvcr_runtime"):
                self._closed = True
                return
            self._runtime = error.kvcr_runtime
        while not self._closed:
            # Poll fastest only while transfers are in flight; a batch that only
            # awaits its forward (gather/drain) would otherwise contend with it.
            active = self._fatal is None and (
                self._offloads
                or bool(self._operations)
                or bool(self._early_fetches)
                or any(not b.exhausted or b.active for b in self._batches)
            )
            if active:
                self._idle_wait = _IDLE_WAIT_MIN_SECONDS
            try:
                # A short blocking wait releases the GIL to the forward thread;
                # polling in a loop holds it and the CUDA driver lock instead.
                function, args, future = self._commands.get(
                    timeout=_ACTIVE_WAIT_SECONDS if active else self._idle_timeout()
                )
            except Empty:
                if not active and not self._batches:
                    self._idle_wait = min(
                        self._idle_wait * 2, _IDLE_WAIT_MAX_SECONDS
                    )
            else:
                self._idle_wait = _IDLE_WAIT_MIN_SECONDS
                if function is _WAKE:
                    self._wake_pending = False
                else:
                    try:
                        if self._fatal is not None and function != self._close:
                            raise self._fatal
                        future.set_result(function(*args))
                    except BaseException as error:
                        if function in (self._close, self._reset):
                            if hasattr(error, "kvcr_runtime"):
                                self._runtime = error.kvcr_runtime
                            self._fatal = error
                            for batch in self._batches:
                                self._fail_batch(batch, error, fatal=True)
                        future.set_exception(error)
            if self._fatal is None and not self._closed:
                try:
                    self._progress()
                    self._runtime.log_stats()
                except BaseException as error:
                    self._fatal = error
                    for batch in self._batches:
                        self._fail_batch(batch, error, fatal=True)
                    logger.exception(
                        "KVCR owner failed; retaining transfer ownership until close"
                    )
        while True:
            try:
                _, _, future = self._commands.get_nowait()
            except Empty:
                break
            if future is not None:
                future.set_exception(RuntimeError("KVCR linker is closed"))

    def set_request_context(self, handle, kv_hints):
        hints = (
            msgspec.to_builtins(kv_hints)
            if isinstance(kv_hints, msgspec.Struct)
            else copy.deepcopy(kv_hints)
        )
        self._call(self._set_context, handle, hints)

    def _set_context(self, handle, hints):
        scope = f"{len(handle.rid)}:{handle.rid}:{handle.attempt_id}"
        self._scopes[handle] = scope
        self._request_scopes[handle.rid] = scope
        if hints is not None and self._remote_hints_supported:
            if self._source_rank_offset:
                hints = _offset_source_ports(hints, self._source_rank_offset)
            try:
                self._runtime.client.submit_hint(
                    decode_kv_hints_envelope(hints), request_id=scope
                )
            except ValueError as error:
                # SGLang envelopes may carry actions that KVCR does not consume.
                logger.warning(
                    "Ignoring unsupported KVCR hint for %s: %s", handle.rid, error
                )

    def release_request_context(self, handle):
        if not self._closed:
            self._call(self._release_context, handle)

    def _release_context(self, handle):
        scope = self._scopes.pop(handle, None)
        if scope is not None:
            self._discard_lookup(scope)
            if self._request_scopes.get(handle.rid) == scope:
                self._request_scopes.pop(handle.rid)
            self._released_scopes.add(scope)
            self._cleanup_scopes()

    def _cleanup_scopes(self):
        in_use = {load.scope for load in self._loads.values()}
        for scope in self._released_scopes - in_use:
            self._runtime.client.discard_hint(scope)
            self._released_scopes.remove(scope)

    def lookup(self, rid, transfers):
        prepared = self.layout.group.resolve_transfers(transfers)
        keys = (
            next((tuple(t.keys) for t in transfers if t.name == PoolName.KV), ())
            if prepared
            else ()
        )
        return self._call(self._lookup, rid, keys, prepared)

    def _lookup(self, rid, keys, prepared):
        self._discard_lookup(self._request_scopes.get(rid))
        valid = set(range(1, len(keys) + 1))
        trailing = []
        for transfer in prepared:
            encoded = [self.layout.encode_key(key, transfer.name) for key in keys]
            result = self._runtime.client.query(
                encoded, request_id=self._request_scopes.get(rid)
            )
            if len(result) != len(encoded):
                raise RuntimeError("KVCR query returned an incomplete result")
            if transfer.hit_policy != PoolHitPolicy.ALL_PAGES:
                trailing.append((transfer, encoded, result))
            hits = [
                (status.value, tier.value if tier is not None else None)
                in (("HIT", "DRAM"), ("FETCHABLE", "REMOTE_G2"))
                for status, tier in result
            ]
            if self._shard:
                hits = [
                    hit or self._page_owner(key) != self._gather.rank
                    for hit, key in zip(hits, encoded)
                ]
            missing = [0]
            for hit in hits:
                missing.append(missing[-1] + (not hit))
            window = max(1, len(transfer.keys))
            valid = {
                end
                for end in valid
                if missing[end]
                == missing[
                    0
                    if transfer.hit_policy == PoolHitPolicy.ALL_PAGES
                    else max(0, end - window)
                ]
            }
        scope = self._request_scopes.get(rid)
        if trailing and valid and scope is not None:
            self._start_early_fetch(scope, max(valid), trailing)
        return sorted(valid)

    def _use_remote_trailing_probe(self):
        return self._remote_trailing_probe and callable(
            getattr(self._runtime.client, "probe_remote", None)
        )

    def _start_early_fetch(self, scope, pages, trailing):
        """Confirm the peer-resident trailing window of the longest candidate.

        Uses metadata-only ``probe_remote`` when enabled and supported (1-hop
        peer->VRAM delivery), falling back to ``fetch`` otherwise; starting at
        lookup overlaps confirmation with cross-rank candidate reduction.
        """
        claims = self._lookup_claims.setdefault(scope, {})
        early = _Confirm(claims)
        use_probe = self._use_remote_trailing_probe()
        for transfer, encoded, result in trailing:
            start = max(0, pages - max(1, len(transfer.keys)))
            pending = [
                key
                for key, (status, tier) in zip(
                    encoded[start:pages], result[start:pages]
                )
                if status.value == "FETCHABLE"
                and tier is not None
                and tier.value == "REMOTE_G2"
                and key not in claims
                and (not self._shard or self._page_owner(key) == self._gather.rank)
            ]
            if not pending:
                continue
            labels = [
                label
                for component in self.layout._labels[transfer.name]
                for label in component
            ]
            if use_probe:
                handle = self._runtime.client.probe_remote(
                    pending, request_id=scope, expected_layout=labels
                )
                self._operations[handle] = _Operation(
                    early, set(pending), remote_probe=True
                )
            else:
                handle = self._runtime.client.fetch(
                    pending, request_id=scope, expected_layout=labels
                )
                self._operations[handle] = _Operation(early, set(pending))
            early.active += 1
        if early.active:
            self._early_fetches[scope] = early

    def _await_early_fetch(self, scope):
        early = self._early_fetches.pop(scope, None)
        while early is not None and early.active:
            self._completed_event.clear()
            self._progress()
            if early.active:
                self._completed_event.wait(timeout=_ACTIVE_WAIT_SECONDS)

    def _release_claims(self, claims):
        claims = [claim for claim in claims if claim is not _REMOTE]
        if claims:
            released = self._runtime.client.release(claims)
            if len(released) != len(claims) or not all(ok for _, ok in released):
                raise RuntimeError("KVCR claim release failed")

    def _discard_lookup(self, scope):
        # A fetch still in flight would add claims after the release.
        self._await_early_fetch(scope)
        claims = self._lookup_claims.get(scope, {})
        self._release_claims([claim for claim in claims.values() if claim is not None])
        self._lookup_claims.pop(scope, None)

    def confirm_lookup(self, rid, transfers, hit_pages):
        prepared = self.layout.group.resolve_transfers(transfers) if hit_pages else ()
        keys = next((tuple(t.keys) for t in transfers if t.name == PoolName.KV), ())
        return self._call(self._confirm_lookup, rid, keys, prepared, hit_pages)

    def _confirm_lookup(self, rid, keys, prepared, hit_pages):
        scope = self._request_scopes.get(rid)
        self._await_early_fetch(scope)
        if not hit_pages:
            self._discard_lookup(scope)
            return False
        windows = {
            t.name: [
                self.layout.encode_key(key, t.name)
                for key in keys[
                    (
                        0
                        if t.hit_policy == PoolHitPolicy.ALL_PAGES
                        else max(0, hit_pages - max(1, len(t.keys)))
                    ) : hit_pages
                ]
                if not self._shard or self._page_owner(key) == self._gather.rank
            ]
            for t in prepared
        }
        windows = {name: window for name, window in windows.items() if window}
        if not windows:
            # A shard owning none of these pages holds no claims for this candidate.
            self._discard_lookup(scope)
            return True
        if scope is None:
            raise RuntimeError("KVCR confirmation requires a request context")
        required = {key for window in windows.values() for key in window}
        claims = self._lookup_claims.setdefault(scope, {})
        stale = claims.keys() - required
        self._release_claims([claims[key] for key in stale if claims[key] is not None])
        for key in stale:
            del claims[key]
        # Keep only this candidate's pages; None remembers misses while retrying.
        if any(key in claims and claims[key] is None for key in required):
            return False
        owner = _Confirm(claims)
        policies = {t.name: t.hit_policy for t in prepared}
        use_probe = self._use_remote_trailing_probe()
        for name, window in windows.items():
            pending = [key for key in window if key not in claims]
            if not pending:
                continue
            if policies[name] == PoolHitPolicy.ALL_PAGES:
                # Fetching would copy peer pages into local DRAM before the load;
                # leave them on the peer.
                pending = self._confirm_remote(pending, scope, claims)
                if not pending:
                    continue
                labels = [
                    label
                    for component in self.layout._labels[name]
                    for label in component
                ]
                handle = self._runtime.client.fetch(
                    pending, request_id=scope, expected_layout=labels
                )
                self._operations[handle] = _Operation(owner, set(pending))
                owner.active += 1
                continue
            labels = [
                label for component in self.layout._labels[name] for label in component
            ]
            if use_probe:
                remote_keys, local_keys = self._split_remote_keys(pending, scope)
                if remote_keys:
                    handle = self._runtime.client.probe_remote(
                        remote_keys, request_id=scope, expected_layout=labels
                    )
                    self._operations[handle] = _Operation(
                        owner, set(remote_keys), remote_probe=True
                    )
                    owner.active += 1
                pending = local_keys
            if not pending:
                continue
            handle = self._runtime.client.fetch(
                pending, request_id=scope, expected_layout=labels
            )
            self._operations[handle] = _Operation(owner, set(pending))
            owner.active += 1
        while owner.active:
            self._completed_event.clear()
            self._progress()
            if owner.active:
                self._completed_event.wait(timeout=_ACTIVE_WAIT_SECONDS)
        return all(claims.get(key) is not None for key in required)

    def _split_remote_keys(self, keys, scope):
        """Partition ``keys`` into peer-resident (REMOTE_G2) and local/other keys."""
        remote = []
        local = []
        statuses = self._runtime.client.query(keys, request_id=scope)
        for key, (status, tier) in zip(keys, statuses):
            if (
                status.value == "FETCHABLE"
                and tier is not None
                and tier.value == "REMOTE_G2"
            ):
                remote.append(key)
            else:
                local.append(key)
        return remote, local

    def _confirm_remote(self, keys, scope, claims):
        """Claim peer-resident keys without copying; return the rest."""
        local = []
        statuses = self._runtime.client.query(keys, request_id=scope)
        for key, (status, tier) in zip(keys, statuses):
            if (
                status.value == "FETCHABLE"
                and tier is not None
                and tier.value == "REMOTE_G2"
            ):
                claims[key] = _REMOTE
            else:
                local.append(key)
        return local

    def load(self, rid, transfers):
        prepared = self.layout.prepare(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        plan, slots = (), {}
        if self._gather is not None:
            resolved = self.layout.group.resolve_transfers(
                transfers, allow_partial=True, allow_missing_kv=True
            )
            plan = tuple((PoolName(t.name).value, tuple(t.keys)) for t in resolved)
            slots = {t.name: t.host_indices for t in resolved}
        return self._call(self._load, rid, prepared, plan, slots)

    def _load(self, rid, prepared, plan=(), slots=None):
        scope = self._request_scopes.get(rid)
        if not prepared:
            self._discard_lookup(scope)
            return False
        if rid in self._loads:
            raise RuntimeError(f"KVCR load already accepted for {rid}")
        claims = self._lookup_claims.pop(scope, {})
        load = _Load(
            rid,
            scope,
            prepared,
            [claim for claim in claims.values() if claim not in (None, _REMOTE)],
            plan,
            slots or {},
        )
        self._loads[rid] = load
        self._queued.append(load)
        return True

    def cancel_queued_load(self, rid):
        return self._call(self._cancel_queued_load, rid)

    def _cancel_queued_load(self, rid):
        load = self._loads.get(rid)
        if load is None or load not in self._queued:
            return False
        self._queued.remove(load)
        self._loads.pop(rid)
        self._release_claims(load.claims)
        self._cleanup_scopes()
        return True

    def finish_layer_wise_loading(self, counter_index):
        if counter_index < 0:
            return True
        # Layer readiness alone is not terminal native ownership: wait for the
        # whole batch to drain, including failed operations and source claims.
        completion = self._call(self._batch_results.pop, counter_index)
        landed = completion.result()
        self.layer_done_counter.finish(counter_index)
        return landed

    def _freeze_gc_once(self):
        if self._gc_frozen:
            return
        # Keep the mature model graph out of GC scans triggered by transfer metadata.
        # Full collections rescan post-freeze transfer metadata (100-200 ms on DSv4),
        # at different times per rank, stalling the rest of the TP group in collectives.
        gen0, gen1, _ = gc.get_threshold()
        freeze_gc(
            "KVCR direct linker",
            (gen0, gen1, self._full_gc_threshold) if self._full_gc_threshold else None,
        )
        self._gc_frozen = True

    def start_layer_wise_loading(self):
        if self._closed:
            raise RuntimeError("KVCR linker is closed")
        if self._fatal is not None:
            raise self._fatal
        # Synchronous load/start/reset calls keep this queue visible to the scheduler.
        # Queueing depends on the transfers alone, so every rank sees the same
        # emptiness and skips the plan check together.
        if not self._queued:
            return -1
        gather = self._prepare_gather() if self._gather is not None else None
        self._freeze_gc_once()
        ready = self.record_transfer_ready()
        index = self._call(self._start, ready, gather is not None)
        if gather is not None:
            self._gather_loads[index] = [0, gather, ready]
        return index

    def _prepare_gather(self):
        # Ranks may adopt different slots but must load the same pages in the
        # same order.
        queued = tuple(self._queued)
        digest = hashlib.sha256(
            repr([(load.rid, load.plan) for load in queued]).encode()
        ).digest()
        # MIN of (v, -v) equals (v, -v) only if every rank holds the same v.
        value = int.from_bytes(digest[:7], "little")
        bounds = torch.tensor([value, -value], dtype=torch.int64)
        torch.distributed.all_reduce(
            bounds, op=torch.distributed.ReduceOp.MIN, group=self._tp_group
        )
        if int(bounds[0]) != value or -int(bounds[1]) != value:
            if self._shard:
                # Sharded sources hold only their own pages; all-rank reads would miss.
                raise RuntimeError(
                    "KVCR load plans differ across TP ranks; "
                    "all-rank reads cannot recover from sharded storage"
                )
            logger.warning("KVCR load plans differ across ranks; all ranks read")
            return None
        slots, owners = {}, {}
        for load in queued:
            for name, indices in load.slots.items():
                slots.setdefault(name, []).append(indices)
            for name, page_keys in load.plan:
                owners.setdefault(PoolName(name), []).extend(
                    self._page_owner(key) for key in page_keys
                )
        return self._gather.prepare(
            {name: torch.cat(parts) for name, parts in slots.items()}, owners
        )

    def _start(self, ready, split=False):
        if not self._queued:
            return -1
        loads, self._queued = tuple(self._queued), []
        index = self.layer_done_counter.update_producer()
        batch = _Batch(
            index,
            loads,
            ready,
            self._layer_work(self._owned(loads) if split else loads),
            [1] * self.pool_group.num_layers,
            gather_pending=split,
        )
        self._batch_results[index] = batch.completion
        self._batches.append(batch)
        return index

    def _page_owner(self, key):
        """Owning TP rank of a storage key: every pool of a page shares one owner."""
        decoded = self.layout.decode_key(key) if isinstance(key, bytes) else None
        page_hash = decoded[1] if decoded is not None else key
        return int(page_hash[:16], 16) % self._gather.size

    def _owned(self, loads):
        """Loads restricted to the pages this rank owns."""
        owned = []
        for load in loads:
            transfers = []
            for transfer in load.transfers:
                picks = [
                    i
                    for i, key in enumerate(transfer.keys)
                    if self._page_owner(key) == self._gather.rank
                ]
                if picks:
                    transfers.append(
                        replace(
                            transfer,
                            keys=tuple(transfer.keys[i] for i in picks),
                            locations=tuple(transfer.locations[i] for i in picks),
                        )
                    )
            owned.append(replace(load, transfers=tuple(transfers)))
        return owned

    def _gather_loaded_layers(self, index, threshold):
        state = self._gather_loads.get(index)
        if state is None:
            return
        first, prepared, ready = state
        stream = torch.cuda.current_stream()
        if first == 0:
            ready.wait(stream)
        # A layer may be waited on more than once or skipped: gather each layer
        # once, in order, on the forward stream.
        for layer in range(first, threshold + 1):
            self._gather.gather_layer(layer, prepared)
        if threshold == self.pool_group.num_layers - 1:
            done = torch.cuda.Event()
            done.record()
            del self._gather_loads[index]
            # The owner drains the batch once the forward stream passes this event.
            with self._command_lock:
                if not self._closed:
                    self._commands.put((self._finish_gather, (index, done), Future()))
        else:
            state[0] = max(first, threshold + 1)

    def _finish_gather(self, index, done):
        for batch in self._batches:
            if batch.index == index:
                batch.gather_done = done
                return

    def _layer_work(self, loads):
        num_layers = self.pool_group.num_layers
        group_size = self._load_layer_group
        use_uniform = callable(
            getattr(type(self._runtime.client), "deliver_uniform", None)
        )
        limit = self._load_max_descriptors
        key_set_cache: dict[int, frozenset[bytes]] = {}
        for start in range(0, num_layers, group_size):
            layers = tuple(range(start, min(start + group_size, num_layers)))
            layer_arg = layers[0] if len(layers) == 1 else layers
            for load in loads:
                if use_uniform:
                    for labels, keys, elem_indices in self.layout.uniform_mappings(
                        load.transfers, layer_arg
                    ):
                        n_labels = len(labels)
                        if limit is None or len(keys) * n_labels <= limit:
                            cache_id = id(keys)
                            ks = key_set_cache.get(cache_id)
                            if ks is None:
                                ks = frozenset(keys)
                                key_set_cache[cache_id] = ks
                            yield (
                                layers,
                                load.scope,
                                _UniformWork(labels, keys, elem_indices, ks),
                            )
                        else:
                            step = max(1, limit // n_labels)
                            for off in range(0, len(keys), step):
                                ck = keys[off : off + step]
                                ce = elem_indices[off : off + step]
                                yield (
                                    layers,
                                    load.scope,
                                    _UniformWork(labels, ck, ce, frozenset(ck)),
                                )
                else:
                    for blocks in self.layout.mappings(load.transfers, layer_arg):
                        for chunk in self._split_delivery(blocks):
                            yield layers, load.scope, chunk
            # The sentinel accounts for work not yet submitted in these layers.
            yield layers, None, None

    def _split_delivery(self, blocks):
        limit = self._load_max_descriptors
        if limit is None:
            yield blocks
            return
        chunk, descriptors = {}, 0
        for key, refs in blocks.items():
            # KVCR resolves the source for all pieces of a key together.
            if chunk and descriptors + len(refs) > limit:
                yield chunk
                chunk, descriptors = {}, 0
            chunk[key] = refs
            descriptors += len(refs)
        if chunk:
            yield chunk

    def offload(self, transfers, session_id=None):
        # Row conversion copies indices to CPU and waits for queued GPU work.
        # Snapshot on the producer stream; prepare only after its event is ready.
        keys = self.layout.encoded_keys(transfers, allow_partial=True)
        if not keys:
            return False
        self._freeze_gc_once()
        transfers = tuple(
            replace(
                transfer,
                keys=list(transfer.keys) if transfer.keys is not None else None,
                device_indices=(
                    transfer.device_indices.clone()
                    if isinstance(transfer.device_indices, torch.Tensor)
                    else transfer.device_indices
                ),
                host_indices=(
                    transfer.host_indices.clone()
                    if isinstance(transfer.host_indices, torch.Tensor)
                    else transfer.host_indices
                ),
            )
            for transfer in transfers
        )
        ready = self.record_transfer_ready()
        return self._call(self._offload, transfers, ready, keys)

    def _offload(self, transfers, ready, keys):
        self._unacknowledged_keys.update(keys)
        self._offloads.append(
            _Offload(transfers, ready, tuple(self._loads.values()), keys)
        )
        return True

    def _prepare_offload(self, transfers):
        # The producer event is ready, but later compute may already occupy its
        # stream. Index readback must not stall the KVCR progress owner behind it.
        context = (
            torch.cuda.stream(self._prepare_stream)
            if self._prepare_stream is not None
            else nullcontext()
        )
        with context:
            prepared = self.layout.prepare(list(transfers), allow_partial=True)
        if self._shard:
            prepared = tuple(
                replace(
                    t,
                    keys=tuple(t.keys[i] for i in picks),
                    locations=tuple(t.locations[i] for i in picks),
                )
                for t in prepared
                if (
                    picks := [
                        i
                        for i, key in enumerate(t.keys)
                        if self._page_owner(key) == self._gather.rank
                    ]
                )
            )
        sizes = {region.label: region.size for region in self.layout.registrations}
        batches = []
        if callable(getattr(type(self._runtime.client), "deposit_uniform", None)):
            for labels, keys, elem_indices in self.layout.uniform_mappings(prepared):
                n_labels = len(labels)
                key_bytes = sum(sizes[lbl] for lbl in labels)
                if (
                    key_bytes > _MAX_DEPOSIT_BYTES
                    or n_labels > _MAX_DEPOSIT_DESCRIPTORS
                ):
                    raise ValueError("KVCR page exceeds native deposit limits")
                step = min(
                    _MAX_DEPOSIT_BYTES // key_bytes if key_bytes > 0 else len(keys),
                    _MAX_DEPOSIT_DESCRIPTORS // n_labels,
                )
                step = max(1, step)
                for off in range(0, len(keys), step):
                    ck = keys[off : off + step]
                    ce = elem_indices[off : off + step]
                    batches.append(_UniformWork(labels, ck, ce, frozenset(ck)))
            return batches
        for blocks in self.layout.mappings(prepared):
            batch, size, descriptors = {}, 0, 0
            for key, refs in blocks.items():
                key_bytes = sum(sizes[ref.label] for ref in refs)
                if (
                    key_bytes > _MAX_DEPOSIT_BYTES
                    or len(refs) > _MAX_DEPOSIT_DESCRIPTORS
                ):
                    raise ValueError("KVCR page exceeds native deposit limits")
                if batch and (
                    size + key_bytes > _MAX_DEPOSIT_BYTES
                    or descriptors + len(refs) > _MAX_DEPOSIT_DESCRIPTORS
                ):
                    batches.append(batch)
                    batch, size, descriptors = {}, 0, 0
                batch[key] = refs
                size += key_bytes
                descriptors += len(refs)
            if batch:
                batches.append(batch)
        # Prepare before submitting: invalid pages cannot leave partial work.
        # _progress serializes chunks and acknowledges the whole offload only
        # after terminal completion, retaining all keys while DMA is uncertain.
        return batches

    def _fail_batch(self, batch, error, *, fatal=False):
        batch.error = error
        batch.exhausted = True
        batch.work = None
        self.layer_done_counter.fail(batch.index, error)
        if fatal and not batch.completion.done():
            # Unblock the scheduler with a fatal error, not a reusable failed
            # load. Native registrations and private slots remain retained.
            batch.completion.set_exception(error)

    def _idle_timeout(self):
        if not self._batches:
            if getattr(self, "_operations", None) or getattr(
                self, "_early_fetches", None
            ):
                return _IDLE_WAIT_MIN_SECONDS
            return getattr(self, "_idle_wait", _IDLE_WAIT_MIN_SECONDS)
        if all(
            batch.gather_pending
            and batch.error is None
            and (
                batch.gather_done is None
                or (
                    getattr(batch, "completion", None) is not None
                    and batch.completion.done()
                )
            )
            for batch in self._batches
        ):
            # Polling here only takes the GIL and the CUDA driver lock from the
            # forward thread while it launches or executes the gathered layers.
            return _FORWARD_WAIT_SECONDS
        return 0.0005

    def _drain_completed(self) -> bool:
        """Poll KVCR completions and unblock finished layers.

        Returns False if uncertain DMA hazards require holding all operations.
        """
        results = list(self._runtime.client.poll_completed())
        while self._runtime.events:
            event = self._runtime.events.popleft()
            if getattr(event, "state", None) == "uncertain":
                self._hazards.add(event.op_handle)
            elif getattr(event, "state", None) == "quiesced":
                self._hazards.discard(event.op_handle)
            else:
                raise event
        for handle, result in results:
            operation = self._operations[handle]
            operation.result = result
            if result.keys() != operation.keys or not all(
                entry.success for entry in result.values()
            ):
                if isinstance(operation.owner, _Batch):
                    if operation.owner.error is None:
                        statuses = Counter(
                            (str(entry.status), entry.reason)
                            for entry in result.values()
                            if not entry.success
                        )
                        logger.warning(
                            "KVCR restore failed: batch=%d layers=%s keys=%d "
                            "results=%d failures=%s",
                            operation.owner.index,
                            operation.layers,
                            len(operation.keys),
                            len(result),
                            dict(statuses),
                        )
                    self._fail_batch(
                        operation.owner, RuntimeError(f"KVCR delivery {handle} failed")
                    )
                elif isinstance(operation.owner, _Offload):
                    operation.owner.success = False
                    operation.owner.exhausted = True
        # Lifecycle handles may name internal copies rather than public ops.
        # Conservatively retain every accepted operation while DMA is uncertain.
        if self._hazards:
            return False
        for handle, operation in list(self._operations.items()):
            if operation.result is None:
                continue
            owner = operation.owner
            owner.active -= 1
            if isinstance(owner, _Batch):
                for layer in operation.layers:
                    owner.remaining[layer] -= 1
                    self._complete_layer(owner, layer)
            elif isinstance(owner, _Confirm):
                owner.claims.update(dict.fromkeys(operation.keys))
                owner.claims.update(
                    (
                        key,
                        _REMOTE if operation.remote_probe else entry.release_handle,
                    )
                    for key, entry in operation.result.items()
                    if entry.success
                )
            del self._operations[handle]
        return True

    def _progress(self):
        if not self._drain_completed():
            return
        deliveries = sum(
            isinstance(op.owner, _Batch) for op in self._operations.values()
        )
        # Interleave poll_completed() between layer-group deliveries so early
        # layer groups (e.g., Layers 0-3) complete and unblock the GPU forward
        # pass while later groups are still being submitted, and yield to
        # pending scheduler commands instead of starving them behind a full
        # multi-group submission burst.
        yielded = False
        for batch in self._batches:
            if not _is_ready(batch):
                continue
            while not batch.exhausted and deliveries < _DELIVERY_WINDOW:
                try:
                    layers, scope, blocks = next(batch.work)
                except StopIteration:
                    batch.exhausted = True
                    break
                if blocks is None:
                    for layer in layers:
                        batch.remaining[layer] -= 1
                        self._complete_layer(batch, layer)
                    continue
                started = time.perf_counter()
                if isinstance(blocks, _UniformWork):
                    handle = self._runtime.client.deliver_uniform(
                        blocks.keys,
                        blocks.labels,
                        blocks.elem_indices,
                        request_id=scope,
                        end_point_name=self.layout.endpoint_name,
                    )
                    n_keys = len(blocks.keys)
                    op_keys: set[bytes] | frozenset[bytes] = blocks.key_set
                else:
                    handle = self._runtime.client.deliver(blocks, request_id=scope)
                    n_keys = len(blocks)
                    op_keys = set(blocks)
                logger.debug(
                    "KVCR submission batch=%d layers=%s keys=%d cpu_ms=%.3f",
                    batch.index,
                    layers,
                    n_keys,
                    (time.perf_counter() - started) * 1000,
                )
                self._operations[handle] = _Operation(batch, op_keys, layers)
                batch.active += 1
                for layer in layers:
                    batch.remaining[layer] += 1
                deliveries += 1
                if not self._commands.empty():
                    yielded = True
                    break
                if not self._drain_completed():
                    return
                deliveries = sum(
                    isinstance(op.owner, _Batch) for op in self._operations.values()
                )
            if yielded:
                break
        # Unblock finish_layer_wise_loading() as soon as native KVCR transfers
        # for a batch have drained (before waiting for GPU-side gather_done),
        # preserving CPU/GPU overlap while keeping _completed_loads/load.done
        # gated on gather_done below.
        for batch in self._batches:
            if (
                batch.exhausted
                and not batch.active
                and not batch.completion.done()
            ):
                for load in batch.loads:
                    if load.claims:
                        self._release_claims(load.claims)
                        load.claims = []
                batch.completion.set_result(batch.error is None)
        # Completion queues preserve admission order even if transport does not.
        while (
            self._batches
            and self._batches[0].exhausted
            and not self._batches[0].active
            and (
                not self._batches[0].gather_pending
                or self._batches[0].error is not None
                or (
                    self._batches[0].gather_done is not None
                    and self._batches[0].gather_done.query()
                )
            )
        ):
            batch = self._batches.popleft()
            logger.debug(
                "KVCR batch=%d drained_ms=%.3f success=%s",
                batch.index,
                (time.perf_counter() - batch.started) * 1000,
                batch.error is None,
            )
            for load in batch.loads:
                if load.claims:
                    self._release_claims(load.claims)
                    load.claims = []
                load.done, load.error = True, batch.error
                del self._loads[load.rid]
            self._completed_loads.put([load.rid for load in batch.loads])
            self._cleanup_scopes()
            if not batch.completion.done():
                batch.completion.set_result(batch.error is None)
        if self._offloads:
            task = self._offloads[0]
            if not _is_ready(task) or any(not load.done for load in task.dependencies):
                return
            if any(load.error for load in task.dependencies):
                task.success, task.exhausted = False, True
            if not task.exhausted and not task.active:
                if not self._commands.empty():
                    return
                if task.work is None:
                    try:
                        task.work = iter(self._prepare_offload(task.transfers))
                    except Exception:
                        logger.exception("KVCR offload preparation failed")
                        task.success, task.exhausted = False, True
                if not task.exhausted:
                    blocks = next(task.work, None)
                    if blocks is None:
                        task.exhausted = True
                    elif isinstance(blocks, _UniformWork):
                        handle = self._runtime.client.deposit_uniform(
                            blocks.keys,
                            blocks.labels,
                            blocks.elem_indices,
                            end_point_name=self.layout.endpoint_name,
                        )
                        self._operations[handle] = _Operation(task, blocks.key_set)
                        task.active += 1
                    else:
                        handle = self._runtime.client.deposit(blocks)
                        self._operations[handle] = _Operation(task, set(blocks))
                        task.active += 1
            if task.exhausted and not task.active:
                self._completed_offloads.put((task.success, task.keys))
                self._offloads.popleft()

    def _complete_layer(self, batch, layer):
        if not batch.error and batch.remaining[layer] == 0:
            logger.debug(
                "KVCR batch=%d layer=%d ready_ms=%.3f",
                batch.index,
                layer,
                (time.perf_counter() - batch.started) * 1000,
            )
            self.layer_done_counter.complete(batch.index, layer)

    def num_completed_loads(self):
        return self._completed_loads.qsize()

    def pop_completed_load(self):
        return self._completed_loads.get_nowait()

    def num_completed_offloads(self):
        return self._completed_offloads.qsize()

    def pop_completed_offload(self):
        return self._call(self._pop_completed_offload)

    def _pop_completed_offload(self):
        success, keys = self._completed_offloads.get_nowait()
        for key in keys:
            self._unacknowledged_keys[key] -= 1
            if not self._unacknowledged_keys[key]:
                del self._unacknowledged_keys[key]
        return success

    def pop_storage_removals(self):
        return self._call(self._pop_storage_removals)

    def _pop_storage_removals(self):
        # A delayed rank-agreed acknowledgement must not resurrect an eviction.
        return [
            self._runtime.removals.pop(key)
            for key in list(self._runtime.removals)
            if key not in self._unacknowledged_keys
        ]

    def reset(self):
        self._call(self._reset)
        self._gather_loads.clear()

    def _reset(self):
        self._runtime.close()
        removals = self._runtime.removals
        for batch in self._batches:
            self._fail_batch(batch, RuntimeError("KVCR linker reset"))
        self._loads.clear()
        self._queued.clear()
        self._batches.clear()
        for completion in self._batch_results.values():
            if not completion.done():
                completion.set_result(False)
        self._batch_results.clear()
        self._offloads.clear()
        self._unacknowledged_keys.clear()
        self._operations.clear()
        self._hazards.clear()
        self._scopes.clear()
        self._request_scopes.clear()
        self._lookup_claims.clear()
        self._early_fetches.clear()
        self._released_scopes.clear()
        self._completed_loads = Queue()
        self._completed_offloads = Queue()
        self.layer_done_counter.reset()
        self._runtime = self._make_runtime()
        # Engine reset must not drop pending removals from retained inventory.
        self._runtime.removals.update(removals)

    def close(self):
        if not self._closed:
            self._call(self._close)
            self._thread.join()

    def _close(self):
        self._runtime.close()
        self._lookup_claims.clear()
        for batch in self._batches:
            self._fail_batch(batch, RuntimeError("KVCR linker closed"))
            if not batch.completion.done():
                batch.completion.set_result(False)
        with self._command_lock:
            self._closed = True
