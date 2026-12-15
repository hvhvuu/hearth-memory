"""v0.3 stage 3: neighbors via recursive CTE, and the graph hop in recall (D-050)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hearthmem import Config, HearthEngine
from hearthmem.models import Fact, format_ts
from hearthmem.store import SQLiteStore
from hearthmem.text import role_words
from tests.fakes import FakeEmbedder


@pytest.fixture
def make_engine(tmp_path: Path, backend: str) -> Iterator[Callable[..., HearthEngine]]:
    engines: list[HearthEngine] = []

    def make(**cfg: Any) -> HearthEngine:
        config = Config.load(
            data_dir=tmp_path, env={}, vector_backend=backend, prefetch_gate="always", **cfg
        )
        eng = HearthEngine(config, embedder=FakeEmbedder(dim=64), llm=None)
        engines.append(eng)
        return eng

    yield make
    for e in engines:
        e.close()


def fact(eng: HearthEngine, text: str, subject: int, **kw: Any) -> int:
    f = Fact(None, text, subject, **kw)
    eng.store.add_fact(f, eng.embedder.embed_passages([text])[0])
    return int(f.id or 0)


def family(eng: HearthEngine) -> dict[str, int]:
    """user -brother-> Sam (backed by a user fact); Sam's own facts; Sam -lives_in-> Denver."""
    user = eng.self_entity_id()
    sam = eng.store.upsert_entity("Sam", "person")
    denver = eng.store.upsert_entity("Denver", "place")
    link = fact(eng, "The user's brother is named Sam.", user, kind="relationship")
    eng.store.upsert_relation(user, "brother", sam, fact_id=link)
    job = fact(eng, "Sam fixes airplane engines at the airport.", sam)
    city = fact(eng, "Sam moved to Denver in 2021.", sam)
    eng.store.upsert_relation(sam, "lives_in", denver, fact_id=city)
    own = fact(eng, "The user fixes old bicycles on weekends.", user)
    return {"user": user, "sam": sam, "denver": denver, "link": link, "job": job, "city": city,
            "own": own}  # fmt: skip


# ---------------------------------------------------------------- store
def test_neighbors_two_hops_nearest_first_no_way_back(
    make_engine: Callable[..., HearthEngine],
) -> None:
    eng = make_engine()
    ids = family(eng)
    one = [(r.rel, e.name) for r, e in eng.store.neighbors(ids["user"], depth=1)]
    assert one == [("brother", "Sam")]
    two = [(r.rel, e.name) for r, e in eng.store.neighbors(ids["user"], depth=2)]
    assert two == [("brother", "Sam"), ("lives_in", "Denver")]
    # depth is capped at 2, and a cycle doesn't loop or come back to the start
    eng.store.upsert_relation(ids["denver"], "home_of", ids["user"])
    three = [(r.rel, e.name) for r, e in eng.store.neighbors(ids["user"], depth=5)]
    assert ("brother", "Sam") in three and ("home_of", "Denver") in three
    assert len(three) == len({r for r, _ in three}) == 3
    assert all(e.id != ids["user"] for _, e in eng.store.neighbors(ids["user"], depth=2))


def test_relation_backed_by_an_expired_fact_is_not_current(
    make_engine: Callable[..., HearthEngine],
) -> None:
    eng = make_engine()
    user = eng.self_entity_id()
    lisbon = eng.store.upsert_entity("Lisbon", "place")
    past = format_ts(datetime.now(UTC) - timedelta(hours=1))
    fid = fact(
        eng, "The user is in Lisbon right now.", user, durability="temporary", expires_at=past
    )
    eng.store.upsert_relation(user, "located_in", lisbon, fact_id=fid)
    assert eng.store.neighbors(user, depth=1) == []
    assert len(eng.store.neighbors(user, depth=1, current_only=False)) == 1
    assert eng.store.relations_for_facts([fid]) == []


def test_current_facts_for(store: SQLiteStore, embedder: FakeEmbedder) -> None:
    sam = store.upsert_entity("Sam", "person")
    vec = embedder.embed_passages(["x"])[0]
    a, b = Fact(None, "Sam a", sam), Fact(None, "Sam b", sam)
    store.add_fact(a, vec)
    store.add_fact(b, vec)
    store.retract(int(a.id or 0), "gone")
    assert [f.id for f in store.current_facts_for([sam, 999])] == [b.id]


# ---------------------------------------------------------------- recall
def test_query_naming_the_relationship_follows_it(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine(graph_min_cos=-1.0)
    ids = family(eng)
    res = eng.recall("tell me about my brother", top_k=5)
    got = {sf.fact.id: sf for sf in res.facts}
    assert ids["link"] in got
    graph = [sf for sf in res.facts if sf.sources == ["graph"]]
    assert {sf.fact.id for sf in graph} <= {ids["job"], ids["city"]} and graph
    parent = got[ids["link"]].score
    assert all(sf.score <= parent for sf in graph)
    assert ids["own"] not in {sf.fact.id for sf in graph}
    assert "graph" in res.timings_ms

    off = make_engine(graph_hop=False)
    res_off = off.recall("tell me about my brother", top_k=5)
    assert all("graph" not in sf.sources for sf in res_off.facts)
    assert "graph" not in res_off.timings_ms


def test_relationship_fact_is_not_followed_unasked(
    make_engine: Callable[..., HearthEngine],
) -> None:
    eng = make_engine(graph_min_cos=-1.0)
    ids = family(eng)
    res = eng.recall("what is the name of the user", top_k=5)
    assert ids["link"] in {sf.fact.id for sf in res.facts}  # the link fact ranks...
    assert all(sf.sources != ["graph"] for sf in res.facts)  # ...but isn't followed


def test_named_entity_is_a_seed_but_never_leads_back_to_the_user(
    make_engine: Callable[..., HearthEngine],
) -> None:
    eng = make_engine(graph_min_cos=-1.0)
    ids = family(eng)
    denver_fact = fact(eng, "Denver hosts a big comic convention every spring.", ids["denver"])
    res = eng.recall("how is Sam doing these days", top_k=8)
    graph = {sf.fact.id for sf in res.facts if sf.sources == ["graph"]}
    assert denver_fact in graph  # Sam -lives_in-> Denver
    assert ids["own"] not in graph  # Sam -brother- user: the user's facts are never pulled in


def test_graph_respects_floor_and_token_budget(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine(graph_min_cos=0.99)
    family(eng)
    res = eng.recall("tell me about my brother", top_k=5)
    assert all(sf.sources != ["graph"] for sf in res.facts)

    eng2 = make_engine(graph_min_cos=-1.0)
    eng2.retriever.config = eng2.config = eng2.config.merged({"max_tokens": 12})
    family_ids = {sf.fact.id for sf in eng2.recall("tell me about my brother").facts}
    assert len(family_ids) <= 1


def test_graph_facts_per_entity(make_engine: Callable[..., HearthEngine]) -> None:
    eng = make_engine(graph_min_cos=-1.0, graph_facts_per_entity=1)
    ids = family(eng)
    extra = [fact(eng, f"Sam collects stamp series number {i}.", ids["sam"]) for i in range(4)]
    res = eng.recall("tell me about my brother", top_k=10)
    graph = [sf for sf in res.facts if sf.sources == ["graph"]]
    assert len(graph) <= 1 and not {sf.fact.id for sf in graph} & set(extra[1:])


def test_role_words() -> None:
    assert role_words("my mom's dog") == {"mother", "dog"}
    assert role_words("The user's mother Linda") == {"mother"}
    assert role_words("my brothers' kids") == {"brother", "child"}
    assert role_words("where do I live") == set()
    np.testing.assert_equal(sorted(role_words("Puppy and kitten")), ["cat", "dog"])
