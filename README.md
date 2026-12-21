# langgraph-agent-memory-mini

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

LangGraph long-term memory store backed by
[agent-memory-mini](https://github.com/Xylos-Labs/agent-memory-mini):
local-first, no server, no API key. Items persist in the same JSONL store
the `agent-memory` CLI reads, so memories written by your graph are
recallable from the terminal, and query search ranks with BM25 (or TF-IDF
semantic recall) instead of embeddings.

## Install

```bash
pip install langgraph-agent-memory-mini
```

## Usage

```python
from langgraph_agent_memory_mini import AgentMemoryStore

store = AgentMemoryStore()  # default agent-memory-mini store
# store = AgentMemoryStore("memory.jsonl", semantic=True)

store.put(("users", "u1"), "profile", {"memory": "Will likes ai"})
item = store.get(("users", "u1"), "profile")
results = store.search(("users",), query="ai")
namespaces = store.list_namespaces(prefix=("users",))
store.delete(("users", "u1"), "profile")
```

Pass it to a graph for cross-thread long-term memory:

```python
graph = builder.compile(store=store)
```

Async variants (`aput`, `aget`, `asearch`, `adelete`, `alist_namespaces`)
work through LangGraph's `BaseStore` interface. Updates replace the
previous item (keeping `created_at`) and deletes really delete. Search
supports metadata `filter` (including `$eq`/`$ne`/`$gt`/`$gte`/`$lt`/
`$lte`/`$in`/`$nin`), `limit` and `offset`. TTL and embedding indexes are
not supported; the `index` argument is ignored and query ranking uses
agent-memory-mini recall.

## License

MIT licensed. Created by Umesh Tharuka Malaviarachchi at Xylos Labs.
