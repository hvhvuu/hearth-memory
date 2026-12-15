"""v0.3 stage 1: device actions never become facts, temporary facts expire (D-045..D-047)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from hearthmem import Config, HearthEngine
from hearthmem.extract import (
    ExtractedFact,
    extraction_system,
    is_device_action,
    is_device_action_fact,
    resolve_expiry,
)
from hearthmem.llm import parse_json_reply
from hearthmem.models import Fact, format_ts, utc_now
from hearthmem.store import SQLiteStore
from tests.fakes import FakeEmbedder, FakeLLM

MST = timezone(timedelta(hours=-7))
MONDAY_6PM = datetime(2026, 12, 14, 18, 0, tzinfo=MST)


def add_all(system: str, user: str, schema: str) -> Any:
    return (
        {"decisions": [{"new_index": 0, "action": "ADD"}]} if schema == "DecisionResponse" else None
    )


@pytest.fixture
def engine_with(tmp_path: Path) -> Iterator[Any]:
    engines: list[HearthEngine] = []

    def make(llm: FakeLLM, **cfg: Any) -> HearthEngine:
        config = Config.load(data_dir=tmp_path, env={}, prefetch_gate="always", **cfg)
        eng = HearthEngine(config, embedder=FakeEmbedder(dim=64), llm=llm)
        engines.append(eng)
        return eng

    yield make
    for e in engines:
        e.close()


# ---------------------------------------------------------------- device actions
@pytest.mark.parametrize(
    "text",
    [
        "set my speaker to 15",
        "can you set the media player volume to 15%",
        "could you please turn my bedroom lamp off",
        "play my discover weekly",
        "please pause my podcast",
        "I want the volume at 20",
        "is my garage door open",
        "go ahead and lock my car",
        "make my music louder",
        "can you cancel my timer",
    ],
)
def test_device_actions_are_recognized(text: str) -> None:
    assert is_device_action(text)


@pytest.mark.parametrize(
    "text",
    [
        "I always keep the thermostat at 68 at night",
        "Always set the volume to 20 when I say good night",
        "My favorite song is Hey Jude",
        "Play it cool, my partner's name is Jordan",
        "Set the record straight, I don't play cello anymore",
        "my brother just moved to Denver",
        "I parked on level 3",
    ],
)
def test_statements_are_not_device_actions(text: str) -> None:
    assert not is_device_action(text)


def test_device_action_fact_filter() -> None:
    turn = "my media player is way too loud"
    assert is_device_action_fact("The user set the media player volume to 15%.", turn)
    assert not is_device_action_fact("The user's media player is too loud.", turn)
    # a standing rule that mentions a device is kept
    rule = "always set the volume to 20 when I say good night"
    assert not is_device_action_fact("The user wants the volume set to 20 at night.", rule)


def test_gate_reason_is_stored_on_the_episode(engine_with: Any) -> None:
    llm = FakeLLM()
    eng = engine_with(llm)
    uid = eng.observe_turn("Jarvis, can you set my media player volume to 15%", "Done.", "s")
    assert eng.flush(5)
    conn = sqlite3.connect(eng.config.resolved_db_path)
    row = conn.execute(
        "SELECT extracted, gate_reason FROM episodes WHERE id = ?", (uid,)
    ).fetchone()
    conn.close()
    assert row == (2, "device action")
    assert llm.calls_for("ExtractionResponse") == []  # no model call for a device action
    assert eng.stats()["episodes_skipped"] == {"device action": 1}


def test_device_action_returned_by_the_model_is_dropped(engine_with: Any) -> None:
    llm = FakeLLM(
        default={
            "facts": [
                {"text": "The user set the media player volume to 15%.", "kind": "instruction"}
            ]
        },
        responder=add_all,
    )
    eng = engine_with(llm)
    uid = eng.observe_turn("my media player is way too loud", "I'll turn it down.", "s")
    assert eng.flush(5)
    out = eng.process_episode(uid)  # already handled; check the store instead
    assert out.status == "already"
    assert eng.store.all_facts() == []


# ---------------------------------------------------------------- expiry rules
def cand(**kw: Any) -> ExtractedFact:
    return ExtractedFact(text=kw.pop("text", "The user did something."), **kw)


def local(ts: str | None) -> datetime:
    assert ts is not None
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(MST)


def test_durable_facts_never_expire() -> None:
    assert resolve_expiry(cand(expires_at="2026-12-20"), MONDAY_6PM, MST) == ("durable", None)


def test_explicit_date_means_through_that_day() -> None:
    d, exp = resolve_expiry(cand(durability="temporary", expires_at="2026-12-19"), MONDAY_6PM, MST)
    assert d == "temporary" and local(exp) == datetime(2026, 12, 20, 0, 0, tzinfo=MST)


def test_explicit_time_is_local() -> None:
    _, exp = resolve_expiry(
        cand(durability="temporary", expires_at="2026-12-14T20:00"), MONDAY_6PM, MST
    )
    assert local(exp) == datetime(2026, 12, 14, 20, 0, tzinfo=MST)


def test_plan_ends_the_day_after_its_date() -> None:
    _, exp = resolve_expiry(
        cand(durability="temporary", kind="plan", valid_from="2026-12-18"), MONDAY_6PM, MST
    )
    assert local(exp) == datetime(2026, 12, 19, 0, 0, tzinfo=MST)


def test_undated_plan_lasts_a_week() -> None:
    _, exp = resolve_expiry(cand(durability="temporary", kind="plan"), MONDAY_6PM, MST)
    assert local(exp) == MONDAY_6PM + timedelta(days=7)


def test_location_now_lasts_12_hours_and_states_3_days() -> None:
    _, parked = resolve_expiry(
        cand(durability="temporary", text="The user parked on level 3."), MONDAY_6PM, MST
    )
    _, sick = resolve_expiry(
        cand(durability="temporary", text="The user has a bad cold."), MONDAY_6PM, MST
    )
    assert local(parked) == MONDAY_6PM + timedelta(hours=12)
    assert local(sick) == MONDAY_6PM + timedelta(days=3)


def test_past_or_garbage_expiry_falls_back_to_the_default() -> None:
    for bad in ("2026-12-01", "next tuesday", "null"):
        _, exp = resolve_expiry(
            cand(durability="temporary", text="The user has a cold.", expires_at=bad),
            MONDAY_6PM,
            MST,
        )
        assert local(exp) == MONDAY_6PM + timedelta(days=3)


def test_prompt_uses_the_time_the_turn_was_said() -> None:
    text = extraction_system(MONDAY_6PM)
    assert "Monday 2026-12-14, 18:00 local time" in text
    assert '{"facts": []}' in text  # braces survived .format()


# ---------------------------------------------------------------- stored + recalled
def test_extracted_temporary_fact_is_stored_with_expiry(engine_with: Any) -> None:
    llm = FakeLLM(
        responses={
            "parked": {
                "facts": [
                    {
                        "text": "The user parked on level 3 of the airport garage.",
                        "durability": "temporary",
                    }
                ]
            }
        },
        responder=add_all,
    )
    eng = engine_with(llm)
    eng.observe_turn("I parked on level 3 of the airport garage", "Got it.", "s")
    assert eng.flush(5)
    [fact] = eng.store.all_facts()
    assert fact.durability == "temporary" and fact.expires_at is not None
    hours = (local(fact.expires_at) - datetime.now(UTC)).total_seconds() / 3600
    assert 11.5 < hours <= 12.01
    assert "level 3" in eng.recall("which level of the airport garage am I parked on").block


def test_expired_fact_drops_out_of_recall_before_consolidation(
    tmp_path: Path, backend: str
) -> None:
    emb = FakeEmbedder(dim=64)
    cfg = Config.load(data_dir=tmp_path, env={}, prefetch_gate="always", vector_backend=backend)
    with HearthEngine(cfg, embedder=emb, llm=None) as eng:
        past = format_ts(datetime.now(UTC) - timedelta(minutes=1))
        future = format_ts(datetime.now(UTC) + timedelta(hours=1))
        old = Fact(None, "The user parked on level 3.", 1, durability="temporary", expires_at=past)
        new = Fact(
            None, "The user parked on level 5.", 1, durability="temporary", expires_at=future
        )
        for f in (old, new):
            eng.store.add_fact(f, emb.embed_passages([f.text])[0])
        assert not old.is_current and new.is_current
        q = "which level am I parked on"
        assert [i for i, _ in eng.store.search_vector(emb.embed_query(q), k=5)] == [new.id]
        assert [i for i, _ in eng.store.search_text(q, k=5)] == [new.id]
        assert [f.id for f in eng.store.facts_about(1)] == [new.id]
        assert "level 5" in eng.recall(q).block and "level 3" not in eng.recall(q).block
        stats = eng.stats()
        assert stats["facts_expired_open"] == 1 and stats["facts_temporary"] == 1
        # still in history
        assert [f.id for f in eng.store.timeline(1)] == [old.id, new.id]


def test_store_rejects_bad_durability_and_normalizes_expiry(store: SQLiteStore) -> None:
    from hearthmem.errors import StoreError

    vec = FakeEmbedder(dim=store.embedding_dim).embed_passages(["x y"])[0]
    with pytest.raises(StoreError, match="durability"):
        store.add_fact(Fact(None, "x y", None, durability="forever"), vec)  # type: ignore[arg-type]
    with pytest.raises(StoreError, match="expires_at"):
        store.add_fact(Fact(None, "x y", None, expires_at="soon"), vec)
    f = Fact(None, "x y", None, durability="temporary", expires_at="2099-01-02T03:04:05+00:00")
    store.add_fact(f, vec)
    assert store.get_facts([f.id or 0])[0].expires_at == "2099-01-02T03:04:05Z"
    assert utc_now() < "2099"


# ---------------------------------------------------------------- reply parsing
def test_reply_parsing_tolerates_think_blocks_and_prose() -> None:
    from hearthmem.extract import ExtractionResponse

    think = (
        '<think>the user mentions a dog...</think>\n{"facts": [{"text": "The user has a dog."}]}'
    )
    prose = 'Here you go:\n{"facts": []}\nHope that helps.'
    assert parse_json_reply(think, ExtractionResponse).facts[0].text == "The user has a dog."
    assert parse_json_reply(prose, ExtractionResponse).facts == []
    with pytest.raises(ValueError):
        parse_json_reply("no json here", ExtractionResponse)


def test_extracted_fact_cleans_null_like_strings() -> None:
    f = ExtractedFact(
        text="The user is ok.", durability="Temporary", expires_at="null", valid_from=""
    )
    assert f.durability == "temporary" and f.expires_at is None and f.valid_from is None
    assert ExtractedFact(text="abc", durability="whatever").durability == "durable"
