"""Forget reaches every logged turn that carries the fact (v0.3.2, D-056)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from hearthmem import Config, HearthEngine
from hearthmem.cli import main
from hearthmem.models import Episode, Fact
from hearthmem.redact import Turn, fact_words
from tests.conftest import FIXED_NOW
from tests.fakes import FakeEmbedder, FakeLLM

GONE = "[forgotten]"


@pytest.fixture
def make(tmp_path: Path, backend: str) -> Iterator[Any]:
    engines: list[HearthEngine] = []

    def build(llm: Any = None, **cfg: Any) -> HearthEngine:
        config = Config.load(
            data_dir=tmp_path, env={}, prefetch_gate="always", vector_backend=backend, **cfg
        )
        eng = HearthEngine(config, embedder=FakeEmbedder(dim=64), llm=llm, clock=lambda: FIXED_NOW)
        engines.append(eng)
        return eng

    yield build
    for e in engines:
        e.close()


def learn(eng: HearthEngine, said: str, fact: str, subject: int | None = None) -> tuple[int, int]:
    """A finished turn and the fact extracted from it: (fact id, user turn id)."""
    uid, _ = eng.store.add_turn("s", said, "Okay.")
    eng.store.mark_episode(uid, 1)
    f = Fact(None, fact, subject or eng.self_entity_id(), source_episode=uid)
    eng.store.add_fact(f, eng.embedder.embed_passages([fact])[0])
    return int(f.id or 0), uid


def turn(eng: HearthEngine, user: str, reply: str = "Okay.", *, pending: bool = False) -> int:
    uid, _ = eng.store.add_turn("later", user, reply)
    if not pending:
        eng.store.mark_episode(uid, 2, "test")
    return uid


def text(eng: HearthEngine, eid: int) -> str:
    return eng.store.get_episodes([eid])[0].text


def disk(eng: HearthEngine) -> bytes:
    """The database as it is on disk while the engine is still open, WAL included."""
    db = eng.config.resolved_db_path
    return b"".join(p.read_bytes() for s in ("", "-wal") if (p := Path(f"{db}{s}")).exists())


# ------------------------------------------------------------------ the three places
def test_recited_replies_are_redacted_every_time(make: Any) -> None:
    eng = make()
    fid, src = learn(eng, "my dog is named Zorbleby", "The user's dog is named Zorbleby.")
    first = turn(eng, "what do you know about me", "You have a dog called Zorbleby.")
    second = turn(eng, "anything else?", "Well, Zorbleby is your dog, and you like tea.")
    other = turn(eng, "how tall is Everest", "About 8,849 metres.")
    gone = eng.forget([fid])
    assert [f.id for f in gone] == [fid] and gone.report.turns_redacted == 2
    assert text(eng, src) == text(eng, first + 1) == text(eng, second + 1) == GONE
    assert text(eng, first) == "what do you know about me"  # the question says nothing
    assert text(eng, other + 1) == "About 8,849 metres."
    assert b"zorbleby" not in disk(eng).lower()


def test_restated_by_the_user(make: Any) -> None:
    eng = make()
    fid, _ = learn(
        eng, "I'm allergic to durian and quinoa", "The user is allergic to durian and quinoa."
    )
    again = turn(eng, "remember I'm allergic to quinoa, and to durian too", "Yes, both of them.")
    assert eng.forget([fid]).report.turns_redacted == 2  # the turn and the reply to it
    assert text(eng, again) == text(eng, again + 1) == GONE
    assert b"durian" not in disk(eng)


@pytest.mark.parametrize(
    ("fact", "said"),
    [
        ("The user is from Tallinn.", "I'm from Tallinn originally"),
        ("The user lives in Tallinn.", "well I live in Tallinn"),
        ("The user is vegetarian.", "you know I\u2019m vegetarian"),
        ("The user's name is Oskar.", "my name is Oskar by the way"),
    ],
)
def test_a_short_fact_restated_word_for_word(make: Any, fact: str, said: str) -> None:
    """One distinctive word isn't enough to guess, but the same statement is no guess."""
    eng = make()
    fid, _ = learn(eng, "(first time)", fact)
    again = turn(eng, said)
    eng.forget([fid])
    assert text(eng, again) == GONE


def test_pending_restatement_cannot_bring_the_fact_back(make: Any) -> None:
    fact = "The user's locker combination is 31 7 19."
    llm = FakeLLM(default={"facts": [{"text": fact}]})
    eng = make(llm)
    fid, _ = learn(eng, "my locker combination is 31 7 19", fact)
    again = turn(eng, "my locker combination is 31, 7, 19", pending=True)
    eng.forget([fid])
    ep = eng.store.get_episodes([again])[0]
    assert ep.text == GONE and ep.extracted == 1
    assert eng.store.pending_episodes() == []
    eng.extract_pending()
    assert eng.process_episode(again).status == "already"
    assert eng.flush(5)
    assert eng.store.all_facts() == [] and llm.calls == []


def test_forgotten_while_the_model_is_reading_the_turn(make: Any) -> None:
    """Extraction has read the turn and is waiting on the model when the forget lands."""
    fact = "The user's sister Mirelle lives in Tallinn."
    box: dict[str, Any] = {}

    def responder(system: str, user: str, schema: str) -> Any:
        box["eng"].forget([box["fid"]])
        return {"facts": [{"text": fact, "subject": "Mirelle", "subject_type": "person"}]}

    eng = box["eng"] = make(FakeLLM(responder=responder))
    box["fid"], _ = learn(eng, "Mirelle, my sister, lives in Tallinn", fact)
    again = turn(eng, "my sister Mirelle lives in Tallinn", pending=True)
    out = eng.process_episode(again)
    assert (out.status, out.reason) == ("done", "forgotten")
    assert eng.store.all_facts() == []
    assert b"Mirelle" not in disk(eng)


def test_the_store_refuses_a_fact_from_a_forgotten_turn(make: Any) -> None:
    from hearthmem.errors import TurnForgottenError

    eng = make()
    fid, src = learn(eng, "I play the theremin", "The user plays the theremin.")
    eng.forget([fid])
    with pytest.raises(TurnForgottenError):
        fact = Fact(None, "The user plays the theremin.", 1, source_episode=src)
        eng.store.add_fact(fact, eng.embedder.embed_passages([fact.text])[0])


def test_summarized_turn(make: Any) -> None:
    """A summary carries the text of the facts its turn produced: here, a turn that first said it
    and was summarized, while the fact being forgotten came from a later turn."""
    eng = make()
    old = (FIXED_NOW - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
    uid, _ = eng.store.add_turn("old", "my cousin Mirelle keeps bees in Tallinn", "Nice.", old)
    eng.store.mark_episode(uid, 1)
    first = Fact(None, "The user's cousin Mirelle keeps bees in Tallinn.", 1, source_episode=uid)
    eng.store.add_fact(first, eng.embedder.embed_passages([first.text])[0])
    fid, _ = learn(eng, "Mirelle has bees", "The user's cousin Mirelle keeps bees in Tallinn.")
    eng.consolidate()
    summary = text(eng, uid)
    assert summary.startswith("[summary] ") and "Mirelle" in summary
    eng.forget([fid])
    assert text(eng, uid) == GONE
    # a summary planned before the forget can't put the text back
    eng.store.summarize_episodes({uid: summary})
    assert text(eng, uid) == GONE


def test_raw_bytes_hold_nothing_after_a_full_history(make: Any) -> None:
    """Fact, profile, entity, relation, audit, reply, restatement: all gone while still open."""
    eng = make()
    uid = eng.self_entity_id()
    pet = eng.store.upsert_entity("Zorbleby", "pet")
    fid, _ = learn(eng, "my parrot Zorbleby sings", "The user's parrot Zorbleby sings opera.")
    eng.store.upsert_relation(uid, "owns", pet, fact_id=fid)
    eng.rebuild_profile()
    turn(eng, "tell me about me", "Your parrot Zorbleby sings opera.")
    turn(eng, "Zorbleby the parrot sings opera again")
    assert b"Zorbleby" in disk(eng)
    eng.forget([fid])
    assert b"zorbleby" not in disk(eng).lower()
    assert "Zorbleby" not in eng.system_prompt_block()


def test_entity_known_from_another_fact_stays(make: Any) -> None:
    eng = make()
    sam = eng.store.upsert_entity("Mirelle", "person")
    fid, _ = learn(eng, "Mirelle lives in Tallinn", "Mirelle lives in Tallinn.", sam)
    learn(eng, "Mirelle is a baker", "Mirelle is a baker.", sam)
    eng.forget([fid])
    assert eng.resolve_entity("Mirelle").id == sam


# ------------------------------------------------------------------ what must be left alone
def test_an_unrelated_turn_that_shares_one_word_is_left_alone(make: Any) -> None:
    eng = make()
    fid, _ = learn(eng, "my dog is named Biscuit", "The user's dog is named Biscuit.")
    bake = turn(eng, "how long do I bake a biscuit", "Bake the biscuit for 12 minutes.")
    dog = turn(eng, "I saw a dog at the park", "Was the dog friendly?")
    assert eng.forget([fid]).report.turns_redacted == 0
    assert text(eng, bake) == "how long do I bake a biscuit"
    assert text(eng, bake + 1) == "Bake the biscuit for 12 minutes."
    assert text(eng, dog + 1) == "Was the dog friendly?"


@pytest.mark.parametrize(
    ("forgotten", "kept", "says_forgotten", "says_kept"),
    [
        (  # two cities
            "The user lived in Tallinn for two years.",
            "The user lived in Oslo for two years.",
            ("I lived in Tallinn for two years", "You lived in Tallinn for a while."),
            ("I lived in Oslo for two years", "You lived in Oslo for a while."),
        ),
        (  # two siblings, same city
            "The user's brother lives in Tallinn.",
            "The user's sister lives in Tallinn.",
            ("my brother lives in Tallinn", "Your brother lives in Tallinn."),
            ("my sister lives in Tallinn", "Your sister lives in Tallinn."),
        ),
        (  # two named siblings
            "The user's sister Mirelle is a nurse in Oslo.",
            "The user's sister Anneke is a nurse in Oslo.",
            ("Mirelle, my sister, is a nurse in Oslo", "Mirelle works in Oslo."),
            ("Anneke, my sister, is a nurse in Oslo", "Anneke works in Oslo."),
        ),
        (  # same words, another number
            "The user parked on level 3 of the garage.",
            "The user parked on level 5 of the garage.",
            ("I parked on level 3 of the garage", "You parked on level 3."),
            ("I parked on level 5 of the garage", "You parked on level 5."),
        ),
    ],
)
def test_one_of_two_similar_facts(
    make: Any,
    forgotten: str,
    kept: str,
    says_forgotten: tuple[str, str],
    says_kept: tuple[str, str],
) -> None:
    eng = make()
    gone, _ = learn(eng, "(one)", forgotten)
    stays, _ = learn(eng, "(two)", kept)
    theirs, ours = turn(eng, *says_forgotten), turn(eng, *says_kept)
    eng.forget([gone])
    assert text(eng, theirs) == text(eng, theirs + 1) == GONE
    assert (text(eng, ours), text(eng, ours + 1)) == says_kept
    assert [f.id for f in eng.store.all_facts()] == [stays]


def test_too_few_words_is_reported_not_guessed(make: Any) -> None:
    eng = make(owner_names=("Oskar",))
    city, _ = learn(eng, "I'm from Tallinn", "The user is from Tallinn.")
    name, _ = learn(eng, "call me Oskar", "The user's name is Oskar.")
    weather = turn(eng, "is it raining in Tallinn", "Yes, it's raining in Tallinn.")
    report = eng.forget([city, name]).report
    assert report.thin == [city, name] and report.turns_left == 1
    assert text(eng, weather) == "is it raining in Tallinn"
    assert text(eng, weather + 1) == GONE  # replies lean towards redacting


def test_own_names_are_never_distinctive() -> None:
    words = fact_words("Oskar Lindqvist plays the cello in Oslo.", ["Oskar Lindqvist"])
    assert words.names == (("oslo",),) and words.content == {"plai", "cello"}
    assert Turn("I play the cello in Oslo", is_user=True).repeats(words)
    assert not Turn("Oskar Lindqvist", is_user=False).repeats(words)


@pytest.mark.parametrize(
    ("reply", "hit"),
    [
        ("You went hiking in the snow.", True),  # two of three words
        ("You hiked a lot.", False),
        ("It will snow tomorrow.", False),
    ],
)
def test_a_reply_needs_two_thirds_of_a_fact_without_names(reply: str, hit: bool) -> None:
    fact = fact_words("The user likes winter hikes in the snow.")
    assert fact.content == {"winter", "hik", "snow"}
    assert Turn(reply, is_user=False).repeats(fact) is hit


def test_numbers_match_however_they_are_written() -> None:
    fact = fact_words("The user's mom's birthday is March 3rd.")
    for said in ("my mother's birthday is March 3", "my mom's birthday is the third of March"):
        assert Turn(said, is_user=True).repeats(fact)
    assert not Turn("my mom's birthday is March 4th", is_user=True).repeats(fact)


# ------------------------------------------------------------------ the command line
def test_cli_says_what_else_it_did_and_never_prints_turns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hearthmem.engine.FastEmbedEmbedder", lambda *a, **k: FakeEmbedder(dim=384))
    args = ["--data-dir", str(tmp_path)]
    with HearthEngine(Config.load(data_dir=tmp_path, env={})) as eng:
        fid, _ = learn(eng, "my dog is Zorbleby", "The user's dog is named Zorbleby.")
        turn(eng, "what's up", "Your dog Zorbleby needs a secretwalk.")
        thin, _ = learn(eng, "I'm from Tallinn", "The user is from Tallinn.")
        backup = eng.store.backup("repair")
    before = backup.read_bytes()
    assert main([*args, "forget", "--id", str(fid), "--id", str(thin)]) == 0
    out = capsys.readouterr().out
    assert "also redacted 1 other logged turn(s)" in out and "secretwalk" not in out
    assert f"#{thin}: too few distinctive words" in out
    assert out.count("backup file(s) still hold the old text") == 1 and "1 backup file(s)" in out
    assert backup.read_bytes() == before  # never touched
    conn = sqlite3.connect(tmp_path / "memory.db")
    assert conn.execute("SELECT count(*) FROM episodes WHERE text LIKE '%Zorb%'").fetchone() == (0,)
    conn.close()


def test_system_episode_is_covered_too(make: Any) -> None:
    eng = make()
    fid, _ = learn(eng, "my dog is Zorbleby", "The user's dog is named Zorbleby.")
    note = eng.store.add_episode(Episode(None, "s", "system", "note: Zorbleby is a dog", ""))
    eng.forget([fid])
    assert text(eng, note) == GONE
