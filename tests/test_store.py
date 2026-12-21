import asyncio

from langgraph_agent_memory_mini import AgentMemoryStore


def make_store(tmp_path):
    return AgentMemoryStore(tmp_path / "memory.jsonl")


def test_put_get_update_delete(tmp_path):
    store = make_store(tmp_path)
    store.put(("users", "u1"), "profile", {"memory": "Will likes ai", "n": 1})
    item = store.get(("users", "u1"), "profile")
    assert item is not None
    assert item.value == {"memory": "Will likes ai", "n": 1}
    assert item.namespace == ("users", "u1")
    created = item.created_at

    store.put(("users", "u1"), "profile", {"memory": "Will likes tea"})
    updated = store.get(("users", "u1"), "profile")
    assert updated.value == {"memory": "Will likes tea"}
    assert updated.created_at == created
    assert updated.updated_at >= created

    # Persistence: a fresh instance over the same file sees the item.
    assert make_store(tmp_path).get(("users", "u1"), "profile") is not None

    store.delete(("users", "u1"), "profile")
    assert store.get(("users", "u1"), "profile") is None
    assert store.get(("users", "u1"), "missing") is None


def test_search_query_filter_and_pagination(tmp_path):
    store = make_store(tmp_path)
    store.put(("users", "u1"), "a", {"memory": "Will likes ai", "kind": "fact"})
    store.put(("users", "u1"), "b", {"memory": "Bob likes coffee", "kind": "fact"})
    store.put(("users", "u2"), "a", {"memory": "Ana studies ai", "kind": "note"})

    hits = store.search(("users",), query="ai")
    assert {hit.key for hit in hits} == {"a"}
    assert len(hits) == 2
    assert all(hit.score is not None for hit in hits)

    filtered = store.search(("users", "u1"), filter={"kind": "fact"})
    assert {hit.key for hit in filtered} == {"a", "b"}

    page = store.search(("users",), limit=1, offset=1)
    assert len(page) == 1


def test_list_namespaces(tmp_path):
    store = make_store(tmp_path)
    store.put(("users", "u1", "prefs"), "a", {"memory": "x"})
    store.put(("users", "u2"), "a", {"memory": "y"})
    store.put(("docs",), "a", {"memory": "z"})

    assert store.list_namespaces(prefix=("users",), max_depth=2) == [
        ("users", "u1"),
        ("users", "u2"),
    ]
    assert store.list_namespaces(suffix=("prefs",)) == [("users", "u1", "prefs")]


def test_async_and_graph_compile(tmp_path):
    store = make_store(tmp_path)

    async def run():
        await store.aput(("users", "u1"), "a", {"memory": "Will likes ai"})
        item = await store.aget(("users", "u1"), "a")
        assert item is not None and item.value["memory"] == "Will likes ai"
        hits = await store.asearch(("users",), query="ai")
        assert len(hits) == 1
        await store.adelete(("users", "u1"), "a")
        assert await store.aget(("users", "u1"), "a") is None

    asyncio.run(run())

    # The store plugs into a compiled graph.
    from langgraph.graph import END, START, MessagesState, StateGraph

    builder = StateGraph(MessagesState)
    builder.add_node("noop", lambda state: {})
    builder.add_edge(START, "noop")
    builder.add_edge("noop", END)
    graph = builder.compile(store=store)
    assert graph.store is store
