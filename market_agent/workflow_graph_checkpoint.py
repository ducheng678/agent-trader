"""Durable LangGraph checkpointer for the governed workflow graph (AGT-03).

``langgraph-checkpoint-sqlite``/``-postgres`` are not dependencies, so this is
a minimal :class:`BaseCheckpointSaver` over the same SQLite/Postgres pattern
the result journal uses (``market_agent.workflow_result_store``). Graph state
is keyed by ``thread_id = workflow_id``; after a crash the graph resumes from
the last completed node.

Serialization is a closed, typed JSON codec rather than pickle or the
permissive msgpack fallback: only the workflow contract models listed in
:data:`_MODELS` (plus JSON scalars, lists, tuples and string-keyed dicts) are
stored and rebuilt, so a tampered checkpoint row cannot instantiate an
arbitrary class. Tuples are preserved, which the graph relies on.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Mapping

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from market_agent import workflow_contracts


def _contract_models() -> dict[str, type[BaseModel]]:
    models: dict[str, type[BaseModel]] = {}
    for name in dir(workflow_contracts):
        value = getattr(workflow_contracts, name)
        if isinstance(value, type) and issubclass(value, BaseModel) and value.__module__ == workflow_contracts.__name__:
            models[f"{value.__module__}:{value.__qualname__}"] = value
    return models


_MODELS = _contract_models()


class GraphStateSerializer:
    """Closed typed JSON codec implementing LangGraph's ``SerializerProtocol``."""

    def _encode(self, value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, tuple):
            return {"__tuple__": [self._encode(item) for item in value]}
        if isinstance(value, list):
            return [self._encode(item) for item in value]
        if isinstance(value, (set, frozenset)):
            return {"__set__": sorted((self._encode(item) for item in value), key=repr)}
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TypeError("graph checkpoint dictionaries need string keys")
            return {"__dict__": {key: self._encode(item) for key, item in value.items()}}
        if isinstance(value, datetime):
            return {"__datetime__": value.isoformat()}
        if isinstance(value, BaseModel):
            key = f"{type(value).__module__}:{type(value).__qualname__}"
            if _MODELS.get(key) is not type(value):
                raise TypeError(f"{key} is not a checkpointable workflow contract")
            return {"__model__": key, "value": value.model_dump_json()}
        if isinstance(value, BaseException):
            # LangGraph records node errors as writes; keep only the type name.
            return {"__error__": type(value).__name__}
        raise TypeError(f"{type(value).__name__} is not checkpointable")

    def _decode(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self._decode(item) for item in value]
        if not isinstance(value, dict):
            return value
        if "__tuple__" in value:
            return tuple(self._decode(item) for item in value["__tuple__"])
        if "__set__" in value:
            return set(self._decode(item) for item in value["__set__"])
        if "__dict__" in value:
            return {key: self._decode(item) for key, item in value["__dict__"].items()}
        if "__datetime__" in value:
            return datetime.fromisoformat(value["__datetime__"])
        if "__model__" in value:
            model = _MODELS.get(str(value["__model__"]))
            if model is None:
                raise ValueError("graph checkpoint names an unknown model")
            return model.model_validate_json(str(value["value"]))
        if "__error__" in value:
            return RuntimeError(str(value["__error__"]))
        raise ValueError("graph checkpoint value is malformed")

    def dumps_typed(self, obj: Any) -> tuple[str, bytes]:
        return "workflow-json", json.dumps(self._encode(obj), separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def loads_typed(self, data: tuple[str, bytes]) -> Any:
        kind, payload = data
        if kind == "empty":
            return None
        if kind != "workflow-json":
            raise ValueError("graph checkpoint uses an unsupported encoding")
        return self._decode(json.loads(bytes(payload).decode("utf-8")))


def memory_checkpointer() -> InMemorySaver:
    """Process-local saver with the closed codec (resume within one process)."""
    return InMemorySaver(serde=GraphStateSerializer())


class SqlGraphCheckpointer(BaseCheckpointSaver[str]):
    """Minimal durable saver: checkpoints, channel blobs and pending writes in SQL."""

    def __init__(self, factory: Callable[[], Any], *, postgres: bool, namespace: str = "default") -> None:
        super().__init__(serde=GraphStateSerializer())
        self._factory = factory
        self._postgres = postgres
        self._namespace = namespace
        self._lock = threading.RLock()
        blob = "BYTEA" if postgres else "BLOB"
        with self._transaction() as cursor:
            cursor.execute(f"""CREATE TABLE IF NOT EXISTS market_agent_graph_checkpoints (
                namespace TEXT NOT NULL, thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL,
                checkpoint_id TEXT NOT NULL, parent_id TEXT, checkpoint_type TEXT NOT NULL,
                checkpoint {blob} NOT NULL, metadata_type TEXT NOT NULL, metadata {blob} NOT NULL,
                PRIMARY KEY(namespace, thread_id, checkpoint_ns, checkpoint_id))""")
            cursor.execute(f"""CREATE TABLE IF NOT EXISTS market_agent_graph_blobs (
                namespace TEXT NOT NULL, thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL,
                channel TEXT NOT NULL, version TEXT NOT NULL, value_type TEXT NOT NULL, value {blob} NOT NULL,
                PRIMARY KEY(namespace, thread_id, checkpoint_ns, channel, version))""")
            cursor.execute(f"""CREATE TABLE IF NOT EXISTS market_agent_graph_writes (
                namespace TEXT NOT NULL, thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL,
                checkpoint_id TEXT NOT NULL, task_id TEXT NOT NULL, idx INTEGER NOT NULL,
                channel TEXT NOT NULL, value_type TEXT NOT NULL, value {blob} NOT NULL, task_path TEXT NOT NULL,
                PRIMARY KEY(namespace, thread_id, checkpoint_ns, checkpoint_id, task_id, idx))""")

    @contextmanager
    def _transaction(self):
        with self._lock:
            connection = self._factory()
            cursor = connection.cursor()
            try:
                if not self._postgres:
                    cursor.execute("BEGIN IMMEDIATE")
                yield cursor
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            finally:
                cursor.close()
                connection.close()

    def _execute(self, cursor: Any, sql: str, values: tuple) -> None:
        cursor.execute(sql.replace("?", "%s") if self._postgres else sql, values)

    def _upsert(self) -> str:
        return " ON CONFLICT DO NOTHING"

    # -- reads ---------------------------------------------------------------
    def _tuple(self, cursor: Any, thread_id: str, checkpoint_ns: str, row: Sequence[Any]) -> CheckpointTuple:
        checkpoint_id, parent_id, ctype, cblob, mtype, mblob = row
        checkpoint: Checkpoint = self.serde.loads_typed((ctype, bytes(cblob)))
        values: dict[str, Any] = {}
        for channel, version in checkpoint.get("channel_versions", {}).items():
            self._execute(cursor, "SELECT value_type, value FROM market_agent_graph_blobs WHERE namespace=? "
                          "AND thread_id=? AND checkpoint_ns=? AND channel=? AND version=?",
                          (self._namespace, thread_id, checkpoint_ns, channel, str(version)))
            blob = cursor.fetchone()
            if blob is not None and blob[0] != "empty":
                values[channel] = self.serde.loads_typed((blob[0], bytes(blob[1])))
        self._execute(cursor, "SELECT task_id, channel, value_type, value, task_path FROM market_agent_graph_writes "
                      "WHERE namespace=? AND thread_id=? AND checkpoint_ns=? AND checkpoint_id=? ORDER BY task_id, idx",
                      (self._namespace, thread_id, checkpoint_ns, checkpoint_id))
        writes = [(task, channel, self.serde.loads_typed((vtype, bytes(value))))
                  for task, channel, vtype, value, _ in cursor.fetchall()]
        return CheckpointTuple(
            config={"configurable": {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns,
                                     "checkpoint_id": checkpoint_id}},
            checkpoint={**checkpoint, "channel_values": values},
            metadata=self.serde.loads_typed((mtype, bytes(mblob))),
            pending_writes=writes,
            parent_config=({"configurable": {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns,
                                             "checkpoint_id": parent_id}} if parent_id else None),
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)
        with self._transaction() as cursor:
            columns = "checkpoint_id, parent_id, checkpoint_type, checkpoint, metadata_type, metadata"
            if checkpoint_id:
                self._execute(cursor, f"SELECT {columns} FROM market_agent_graph_checkpoints WHERE namespace=? "
                              "AND thread_id=? AND checkpoint_ns=? AND checkpoint_id=?",
                              (self._namespace, thread_id, checkpoint_ns, checkpoint_id))
            else:
                self._execute(cursor, f"SELECT {columns} FROM market_agent_graph_checkpoints WHERE namespace=? "
                              "AND thread_id=? AND checkpoint_ns=? ORDER BY checkpoint_id DESC LIMIT 1",
                              (self._namespace, thread_id, checkpoint_ns))
            row = cursor.fetchone()
            return None if row is None else self._tuple(cursor, thread_id, checkpoint_ns, row)

    def list(self, config: RunnableConfig | None, *, filter: dict[str, Any] | None = None,
             before: RunnableConfig | None = None, limit: int | None = None) -> Iterator[CheckpointTuple]:
        if config is None:
            return iter(())
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = config["configurable"].get("checkpoint_ns")
        before_id = get_checkpoint_id(before) if before else None
        items: list[CheckpointTuple] = []
        with self._transaction() as cursor:
            self._execute(cursor, "SELECT checkpoint_ns, checkpoint_id, parent_id, checkpoint_type, checkpoint, "
                          "metadata_type, metadata FROM market_agent_graph_checkpoints WHERE namespace=? AND thread_id=? "
                          "ORDER BY checkpoint_id DESC", (self._namespace, thread_id))
            rows = cursor.fetchall()
            for row in rows:
                ns = row[0]
                if checkpoint_ns is not None and ns != checkpoint_ns:
                    continue
                if before_id and row[1] >= before_id:
                    continue
                item = self._tuple(cursor, thread_id, ns, row[1:])
                if filter and not all(item.metadata.get(key) == value for key, value in filter.items()):
                    continue
                items.append(item)
                if limit is not None and len(items) >= limit:
                    break
        return iter(items)

    # -- writes ----------------------------------------------------------------
    def put(self, config: RunnableConfig, checkpoint: Checkpoint, metadata: CheckpointMetadata,
            new_versions: ChannelVersions) -> RunnableConfig:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        copy = dict(checkpoint)
        values: dict[str, Any] = copy.pop("channel_values", {})  # type: ignore[assignment]
        ctype, cblob = self.serde.dumps_typed(copy)
        mtype, mblob = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))
        with self._transaction() as cursor:
            for channel, version in new_versions.items():
                vtype, vblob = (self.serde.dumps_typed(values[channel]) if channel in values else ("empty", b""))
                self._execute(cursor, "INSERT INTO market_agent_graph_blobs (namespace, thread_id, checkpoint_ns, "
                              "channel, version, value_type, value) VALUES (?,?,?,?,?,?,?)" + self._upsert(),
                              (self._namespace, thread_id, checkpoint_ns, channel, str(version), vtype, vblob))
            self._execute(cursor, "INSERT INTO market_agent_graph_checkpoints (namespace, thread_id, checkpoint_ns, "
                          "checkpoint_id, parent_id, checkpoint_type, checkpoint, metadata_type, metadata) "
                          "VALUES (?,?,?,?,?,?,?,?,?)" + self._upsert(),
                          (self._namespace, thread_id, checkpoint_ns, checkpoint["id"],
                           config["configurable"].get("checkpoint_id"), ctype, cblob, mtype, mblob))
        return {"configurable": {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns,
                                 "checkpoint_id": checkpoint["id"]}}

    def put_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str,
                   task_path: str = "") -> None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])
        with self._transaction() as cursor:
            for position, (channel, value) in enumerate(writes):
                index = WRITES_IDX_MAP.get(channel, position)
                vtype, vblob = self.serde.dumps_typed(value)
                if index < 0:
                    self._execute(cursor, "DELETE FROM market_agent_graph_writes WHERE namespace=? AND thread_id=? "
                                  "AND checkpoint_ns=? AND checkpoint_id=? AND task_id=? AND idx=?",
                                  (self._namespace, thread_id, checkpoint_ns, checkpoint_id, task_id, index))
                self._execute(cursor, "INSERT INTO market_agent_graph_writes (namespace, thread_id, checkpoint_ns, "
                              "checkpoint_id, task_id, idx, channel, value_type, value, task_path) "
                              "VALUES (?,?,?,?,?,?,?,?,?,?)" + self._upsert(),
                              (self._namespace, thread_id, checkpoint_ns, checkpoint_id, task_id, index,
                               channel, vtype, vblob, task_path))

    def delete_thread(self, thread_id: str) -> None:
        with self._transaction() as cursor:
            for table in ("market_agent_graph_checkpoints", "market_agent_graph_blobs", "market_agent_graph_writes"):
                self._execute(cursor, f"DELETE FROM {table} WHERE namespace=? AND thread_id=?",
                              (self._namespace, str(thread_id)))


class SqliteGraphCheckpointer(SqlGraphCheckpointer):
    def __init__(self, path: str | Path, *, namespace: str = "default") -> None:
        path = Path(path)
        if str(path) == ":memory:":
            raise ValueError("graph resume requires a durable SQLite file")
        path.parent.mkdir(parents=True, exist_ok=True)
        super().__init__(lambda: sqlite3.connect(path, timeout=30), postgres=False, namespace=namespace)


class PostgresGraphCheckpointer(SqlGraphCheckpointer):
    def __init__(self, connection_factory: Callable[[], Any], *, namespace: str) -> None:
        super().__init__(connection_factory, postgres=True, namespace=namespace)


def durable_checkpoint_configured(environ: Mapping[str, str] | None = None) -> bool:
    source = os.environ if environ is None else environ
    return bool(str(source.get("WORKFLOW_GRAPH_CHECKPOINT_PATH", "") or "").strip()
                or str(source.get("WORKFLOW_GRAPH_CHECKPOINT_BACKEND", "") or "").strip())


_DEFAULT: BaseCheckpointSaver | None = None
_DEFAULT_LOCK = threading.Lock()


def checkpointer_from_environment(environ: Mapping[str, str] | None = None) -> BaseCheckpointSaver:
    """``WORKFLOW_GRAPH_CHECKPOINT_PATH`` (SQLite file) or
    ``WORKFLOW_GRAPH_CHECKPOINT_BACKEND=postgres`` (``MARKET_AGENT_POSTGRES_DSN``);
    a process-local in-memory saver otherwise."""

    source = os.environ if environ is None else environ
    namespace = str(source.get("MARKET_AGENT_TENANT_ID", "default") or "default").strip() or "default"
    backend = str(source.get("WORKFLOW_GRAPH_CHECKPOINT_BACKEND", "") or "").strip().lower()
    if backend == "postgres":
        from market_agent.execution.key_custody import secret_from_environment

        dsn = secret_from_environment(source, "MARKET_AGENT_POSTGRES_DSN", "MARKET_AGENT_POSTGRES_DSN_FILE")
        if not dsn:
            raise ValueError("WORKFLOW_GRAPH_CHECKPOINT_BACKEND=postgres requires MARKET_AGENT_POSTGRES_DSN(_FILE)")
        import psycopg

        return PostgresGraphCheckpointer(lambda: psycopg.connect(dsn), namespace=namespace)
    if backend not in ("", "sqlite", "memory"):
        raise ValueError("WORKFLOW_GRAPH_CHECKPOINT_BACKEND must be sqlite, postgres or memory")
    path = str(source.get("WORKFLOW_GRAPH_CHECKPOINT_PATH", "") or "").strip()
    if path and backend != "memory":
        return SqliteGraphCheckpointer(path, namespace=namespace)
    return memory_checkpointer()


def default_graph_checkpointer() -> BaseCheckpointSaver:
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = checkpointer_from_environment()
        return _DEFAULT
