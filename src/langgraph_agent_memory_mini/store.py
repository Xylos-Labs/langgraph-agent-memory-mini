"""LangGraph long-term memory store backed by agent-memory-mini.

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

``AgentMemoryStore`` implements LangGraph's ``BaseStore`` interface on top
of the local agent-memory-mini JSONL store: no server, no API key, and
every item is also a readable note the ``agent-memory`` CLI can recall.
The exact item value is kept in the note's ``langgraph_item`` field for a
lossless roundtrip. Updates replace the previous note and deletes really
delete, matching ``InMemoryStore`` semantics. Query search ranks with
agent-memory-mini recall (BM25 by default, TF-IDF semantic with
``semantic=True``) instead of embeddings.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_memory import Memory
from agent_memory import store as store_mod
from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
)

TAG = "langgraph"
SESSION = "langgraph"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _readable(namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> str:
    parts = ["/".join(namespace), key]
    for field, field_value in value.items():
        if isinstance(field_value, str):
            parts.append(field_value)
        else:
            parts.append(f"{field}: {json.dumps(field_value, default=str)}")
    return " ".join(parts)[:2000]


def _matches_filter(value: dict[str, Any], filter: dict[str, Any] | None) -> bool:
    if not filter:
        return True
    for field, expected in filter.items():
        actual = value.get(field)
        if isinstance(expected, dict) and any(
            str(op).startswith("$") for op in expected
        ):
            for op, operand in expected.items():
                try:
                    if op == "$eq" and not actual == operand:
                        return False
                    elif op == "$ne" and not actual != operand:
                        return False
                    elif op == "$gt" and not actual > operand:
                        return False
                    elif op == "$gte" and not actual >= operand:
                        return False
                    elif op == "$lt" and not actual < operand:
                        return False
                    elif op == "$lte" and not actual <= operand:
                        return False
                    elif op == "$in" and actual not in operand:
                        return False
                    elif op == "$nin" and actual in operand:
                        return False
                except TypeError:
                    return False
        elif actual != expected:
            return False
    return True


class AgentMemoryStore(BaseStore):
    """LangGraph ``BaseStore`` persisted in agent-memory-mini.

    Usage:
        from langgraph_agent_memory_mini import AgentMemoryStore

        store = AgentMemoryStore()  # default agent-memory-mini store
        store.put(("users", "u1"), "profile", {"memory": "Will likes ai"})
        item = store.get(("users", "u1"), "profile")
        results = store.search(("users",), query="ai")

        # Pass to a graph: builder.compile(store=store)
    """

    def __init__(
        self,
        store: str | Path | None = None,
        *,
        semantic: bool = False,
    ) -> None:
        self._memory = Memory(Path(store) if store else None, session=SESSION)
        self._store_path = self._memory.store_path
        self._semantic = semantic

    # -- record helpers -------------------------------------------------

    def _records(self) -> list[dict[str, Any]]:
        if not Path(self._store_path).exists():
            return []
        return [
            record
            for record in store_mod.load_all(self._store_path)
            if "langgraph_item" in record
        ]

    def _items(self) -> dict[tuple[tuple[str, ...], str], dict[str, Any]]:
        """Latest record per (namespace, key); later writes win."""
        items: dict[tuple[tuple[str, ...], str], dict[str, Any]] = {}
        for record in self._records():
            data = record["langgraph_item"]
            items[(tuple(data["namespace"]), data["key"])] = record
        return items

    @staticmethod
    def _to_item(record: dict[str, Any]) -> Item:
        data = record["langgraph_item"]
        return Item(
            value=dict(data["value"]),
            key=data["key"],
            namespace=tuple(data["namespace"]),
            created_at=_parse_dt(data["created_at"]),
            updated_at=_parse_dt(data["updated_at"]),
        )

    # -- operations -----------------------------------------------------

    def _put(self, op: PutOp) -> None:
        namespace = tuple(op.namespace)
        existing = self._items().get((namespace, op.key))
        if op.value is None:  # delete
            if existing is not None:
                store_mod.delete(self._store_path, existing["id"])
            return
        value = dict(op.value)
        now = _now()
        created_at = (
            existing["langgraph_item"]["created_at"] if existing else now
        )
        if existing is not None:
            store_mod.delete(self._store_path, existing["id"])
        store_mod.append(
            self._store_path,
            _readable(namespace, op.key, value),
            tags=[TAG],
            session=SESSION,
            extra={
                "langgraph_item": {
                    "namespace": list(namespace),
                    "key": op.key,
                    "value": value,
                    "created_at": created_at,
                    "updated_at": now,
                }
            },
        )

    def _get(self, op: GetOp) -> Item | None:
        record = self._items().get((tuple(op.namespace), op.key))
        return self._to_item(record) if record else None

    def _search(self, op: SearchOp) -> list[SearchItem]:
        prefix = tuple(op.namespace_prefix)
        records = [
            record
            for (namespace, _key), record in self._items().items()
            if namespace[: len(prefix)] == prefix
            and _matches_filter(record["langgraph_item"]["value"], op.filter)
        ]
        scores: dict[str, float] = {}
        if op.query:
            hits = self._memory.recall(
                op.query,
                limit=max(len(records), 1),
                tag=TAG,
                semantic=self._semantic,
            )
            rank = {hit["id"]: index for index, hit in enumerate(hits)}
            records = [r for r in records if r["id"] in rank]
            records.sort(key=lambda r: rank[r["id"]])
            scores = {r["id"]: 1.0 / (rank[r["id"]] + 1) for r in records}
        else:
            records.sort(
                key=lambda r: r["langgraph_item"]["updated_at"], reverse=True
            )
        page = records[op.offset : op.offset + op.limit]
        return [
            SearchItem(
                namespace=tuple(r["langgraph_item"]["namespace"]),
                key=r["langgraph_item"]["key"],
                value=dict(r["langgraph_item"]["value"]),
                created_at=_parse_dt(r["langgraph_item"]["created_at"]),
                updated_at=_parse_dt(r["langgraph_item"]["updated_at"]),
                score=scores.get(r["id"]),
            )
            for r in page
        ]

    def _list_namespaces(self, op: ListNamespacesOp) -> list[tuple[str, ...]]:
        namespaces = {namespace for namespace, _key in self._items()}
        for condition in op.match_conditions or ():
            path = tuple(condition.path)
            if condition.match_type == "prefix":
                namespaces = {
                    ns for ns in namespaces if ns[: len(path)] == path
                }
            elif condition.match_type == "suffix":
                namespaces = {
                    ns
                    for ns in namespaces
                    if len(ns) >= len(path) and ns[len(ns) - len(path) :] == path
                }
        if op.max_depth is not None:
            namespaces = {ns[: op.max_depth] for ns in namespaces}
        ordered = sorted(namespaces)
        return ordered[op.offset : op.offset + op.limit]

    # -- BaseStore interface --------------------------------------------

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        results: list[Result] = []
        for op in ops:
            if isinstance(op, PutOp):
                self._put(op)
                results.append(None)
            elif isinstance(op, GetOp):
                results.append(self._get(op))
            elif isinstance(op, SearchOp):
                results.append(self._search(op))
            elif isinstance(op, ListNamespacesOp):
                results.append(self._list_namespaces(op))
            else:  # pragma: no cover - unknown future op
                raise NotImplementedError(f"unsupported operation {op!r}")
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        return self.batch(ops)
