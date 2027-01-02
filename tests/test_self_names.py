"""The user's names after the v0.3.1 review (D-055): learned only from facts where the user is
the subject at the start, never folding someone else's entity into the user, and undoable.

Review finding 1: "The user's sister prefers that people call her Priya." used to teach the user
the name Priya and fold the entity Priya (her facts included) into the user, permanently.
Review finding 2: ``hearth repair --dry-run`` didn't plan with the names a real open learns.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from hearthmem import Config, HearthEngine
from hearthmem.identity import is_about_user, learned_self_names
from hearthmem.models import Fact
from tests.fakes import FakeEmbedder, FakeLLM


@pytest.fixture
def make(tmp_path: Path) -> Iterator[Any]:
    engines: list[HearthEngine] = []

    def build(llm: Any = None, **cfg: Any) -> HearthEngine:
        config = Config.load(data_dir=tmp_path, env={}, prefetch_gate="always", **cfg)
        eng = HearthEngine(config, embedder=FakeEmbedder(dim=64), llm=llm)
        engines.append(eng)
        return eng

    yield build
    for e in engines:
        e.close()


def add(eng: HearthEngine, text: str, entity: int) -> int:
    """Write a fact the way v0.3.0 left it: straight to the store, nothing learned."""
    fact = Fact(None, text, entity)
    eng.store.add_fact(fact, eng.embedder.embed_passages([text])[0])
    return int(fact.id or 0)


def entity_named(eng: HearthEngine, name: str) -> Any:
    return next((e for e in eng.store.all_entities() if e.name == name), None)


# ------------------------------------------------------------------ the review's table
@pytest.mark.parametrize(
    ("text", "about_user", "names"),
    [
        ("The user's sister prefers that people call her Priya.", False, []),
        ("The user's dog is named Biscuit and they call him Biscuit.", False, []),
        ("The user's coworker Sam asked to call him Sammy.", False, []),
        ("The user wants the assistant to call his brother Arjun.", True, []),
        # what still teaches a name: the user, as the subject, at the start
        ("The user's name is Ishaan.", True, ["Ishaan"]),
        ("The user's preferred name is Ish.", True, ["Ish"]),
        ("The user goes by Ish.", True, ["Ish"]),
        ("The user is called Ish.", True, ["Ish"]),
        ("The user wants to be called Ish.", True, ["Ish"]),
        ("The user asked the assistant to call him Ish.", True, ["Ish"]),
        # ...and what doesn't
        ("Everyone should call the user Ish.", False, []),
        ("The user's best friend goes by Ish.", False, []),
        ("The user met a woman who goes by Priya.", True, []),
        ("The user's sister's name is Priya.", False, []),
    ],
)
def test_review_table(text: str, about_user: bool, names: list[str]) -> None:
    assert is_about_user(text) is about_user
    assert learned_self_names([text]) == names


# ------------------------------------------------------------------ finding 1, end to end
def priya_turn(system: str, user: str, schema: str) -> Any:
    if schema == "ExtractionResponse":
        return {
            "facts": [
                {
                    "text": "The user's sister prefers that people call her Priya.",
                    "subject": "Priya",
                    "subject_type": "person",
                }
            ]
        }
    return {"decisions": []}


def test_sisters_nickname_stays_with_the_sister(make: Any) -> None:
    eng = make(FakeLLM(responder=priya_turn))
    eng.remember("The user's name is Ishaan.", decide=False)
    priya = eng.store.upsert_entity("Priya", "person")
    sister_facts = [
        add(eng, "Priya lives in Denver.", priya),
        add(eng, "Priya works as a nurse.", priya),
    ]
    eng.observe_turn(
        "My sister Priya hates her full name, she wants everyone to call her Priya not Priyanka",
        "Got it.",
        "s",
    )
    assert eng.flush(5)
    assert eng.self_names() == ("Ishaan",)  # no alias learned
    assert eng.resolve_entity("Priya").id == priya
    assert {f.id for f in eng.store.facts_about(priya)} >= set(sister_facts)
    for f in eng.store.get_facts(sister_facts):
        assert f.subject_id == priya and f.text.startswith("Priya")
    # and a later open changes nothing either
    eng.close()
    eng2 = make(None)
    assert eng2.self_names() == ("Ishaan",)
    assert entity_named(eng2, "Priya") is not None


def test_pet_sharing_a_name_with_the_user_is_held(
    make: Any, caplog: pytest.LogCaptureFixture
) -> None:
    eng = make(None)
    max_ = eng.store.upsert_entity("Max", "pet")
    park = add(eng, "Max loves the park.", max_)
    with caplog.at_level(logging.WARNING, logger="hearthmem.engine"):
        eng.remember("The user goes by Max.", decide=False)  # learns "Max", tries a repair
    assert "Max" in eng.self_names()
    assert entity_named(eng, "Max") is not None  # the dog isn't folded into the user
    assert eng.store.get_facts([park])[0].subject_id == max_
    [warning] = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert f"entity {max_} (Max)" in warning.getMessage()
    assert "hearth repair --dry-run" in warning.getMessage()


def test_person_with_facts_not_about_the_user_is_held_until_chosen(make: Any) -> None:
    eng = make(None)
    ishaan = eng.store.upsert_entity("Ishaan", "person")
    about = add(eng, "The user is from Seattle.", ishaan)
    other = add(eng, "Ishaan plays the cello.", ishaan)  # could be someone else
    eng.remember("The user's name is Ishaan.", decide=False)
    assert entity_named(eng, "Ishaan") is not None
    plan = eng.repair_self_entity(dry_run=True)
    [held] = plan.held
    assert (
        held["id"] == ishaan
        and held["facts"] == 2
        and "not worded about the user" in held["reason"]
    )
    done = eng.repair_self_entity(fold=[ishaan])  # the owner looked and chose it
    assert done.entities == [ishaan] and done.held == []
    assert {f.subject_id for f in eng.store.get_facts([about, other])} == {eng.self_entity_id()}


def test_entity_with_no_facts_but_relations_is_held(make: Any) -> None:
    eng = make(None)
    priya = eng.store.upsert_entity("Priya", "person")
    eng.store.upsert_relation(eng.self_entity_id(), "sister", priya)
    eng.remember("The user goes by Priya.", decide=False)  # a real but confusing case
    assert entity_named(eng, "Priya") is not None
    assert [r.dst_id for r in eng.store.all_relations()] == [priya]


def test_the_live_case_still_folds_on_its_own(make: Any, tmp_path: Path) -> None:
    eng = make(None)
    ishaan = eng.store.upsert_entity("Ishaan", "person")
    for text in (
        "The user is Ishaan.",
        "The user is a senior at CU Boulder.",
        "The user is from Seattle.",
        "The user ran a marathon in 2023.",
        "The user's name is Ishaan.",
    ):
        add(eng, text, ishaan)
    eng.remember("The user's name is Ishaan.", decide=False)
    assert entity_named(eng, "Ishaan") is None
    assert len(list(tmp_path.glob("memory.db.bak-repair-*"))) == 1


# ------------------------------------------------------------------ undo
def test_forgetting_the_fact_that_taught_a_name_drops_it(make: Any) -> None:
    eng = make(None)
    eng.remember("The user's name is Ishaan.", decide=False)
    ish = eng.remember("The user goes by Ish.", decide=False).fact
    assert eng.self_names() == ("Ishaan", "Ish")
    eng.forget([int(ish.id or 0)])
    assert eng.self_names() == ("Ishaan",)
    assert eng.resolve_subject("Ish", "person") is None
    eng.close()
    assert make(None).self_names() == ("Ishaan",)  # not learned again on open


def test_a_name_taught_by_two_facts_needs_both_forgotten(make: Any) -> None:
    eng = make(None)
    a = eng.remember("The user goes by Ish.", decide=False).fact
    b = eng.remember("The user's nickname is Ish.", decide=False).fact
    eng.forget([int(a.id or 0)])
    assert eng.self_names() == ("Ish",)
    eng.forget([int(b.id or 0)])
    assert eng.self_names() == ()


def test_forget_leaves_no_fact_text_in_the_name_record(make: Any) -> None:
    eng = make(None)
    ish = eng.remember("The user goes by Ish.", decide=False).fact
    eng.forget([int(ish.id or 0)])
    raw = eng.store.get_meta("self_names") or ""
    assert "goes by" not in raw and str(ish.id) not in json.loads(raw)["names"].get("Ish", [])


def test_remove_a_learned_name(make: Any) -> None:
    eng = make(None)
    taught = eng.remember("The user goes by Biscuit.", decide=False).fact  # a bad extraction
    assert "Biscuit" in eng.self_names()
    assert eng.remove_self_name("biscuit") is True
    assert eng.self_names() == ()
    assert eng.remove_self_name("Biscuit") is False
    eng.close()
    eng = make(None)  # the same fact doesn't teach it again on open
    assert eng.self_names() == ()
    assert eng.store.get_facts([int(taught.id or 0)])[0].is_current  # the fact itself stays
    eng.remember("The user's nickname is Biscuit.", decide=False)  # a new statement does
    assert eng.self_names() == ("Biscuit",)


# ------------------------------------------------------------------ CLI
@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeEmbedder:
    from hearthmem import engine as engine_mod

    emb = FakeEmbedder(dim=384)
    monkeypatch.setattr(engine_mod, "shared_embedder", lambda key, factory: emb)
    monkeypatch.setattr(engine_mod, "llm_from_config", lambda cfg: None)
    return emb


def test_cli_names_lists_and_removes(tmp_path: Path, cli_env: FakeEmbedder, capsys: Any) -> None:
    from hearthmem import cli

    cfg = Config.load(data_dir=tmp_path, env={})
    with HearthEngine(cfg, embedder=cli_env, llm=None) as eng:
        fid = eng.remember("The user goes by Ish.", decide=False).fact.id
    assert cli.main(["--data-dir", str(tmp_path), "names"]) == 0
    out = capsys.readouterr().out
    assert "Ish: learned from" in out and f"#{fid} The user goes by Ish." in out
    assert cli.main(["--data-dir", str(tmp_path), "names", "--remove", "Ish"]) == 0
    assert "removed 'Ish'" in capsys.readouterr().out
    assert cli.main(["--data-dir", str(tmp_path), "names", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"names": []}
    assert cli.main(["--data-dir", str(tmp_path), "names", "--remove", "Ish"]) == 1


def test_cli_names_refuses_to_remove_a_config_name(
    tmp_path: Path, cli_env: FakeEmbedder, capsys: Any
) -> None:
    from hearthmem import cli

    (tmp_path / "hearth.toml").write_text('owner_names = ["Ishaan"]\n', encoding="utf-8")
    assert cli.main(["--data-dir", str(tmp_path), "names"]) == 0
    assert "Ishaan: owner_names in the config" in capsys.readouterr().out
    assert cli.main(["--data-dir", str(tmp_path), "names", "--remove", "ishaan"]) == 1
    assert "remove it there" in capsys.readouterr().out


# ------------------------------------------------------------------ finding 2: dry run == real run
def v030_database(db_dir: Path, emb: FakeEmbedder) -> dict[str, int]:
    """A v0.3.0-shaped database: names stated in facts, never learned as aliases; a person
    entity named after the user holding copies; a dog sharing the user's nickname."""
    cfg = Config.load(data_dir=db_dir, env={})
    eng = HearthEngine(cfg, embedder=emb, llm=None, self_repair=False)
    try:
        uid = eng.self_entity_id()
        ids = {
            "name": add(eng, "The user's name is Ishaan.", uid),
            "nick": add(eng, "The user goes by Max.", uid),
            "from": add(eng, "The user is from Seattle.", uid),
        }
        ishaan = eng.store.upsert_entity("Ishaan", "person")
        ids["dup_from"] = add(eng, "The user is from Seattle.", ishaan)
        ids["dup_new"] = add(eng, "The user ran a marathon in 2023.", ishaan)
        dog = eng.store.upsert_entity("Max", "pet")
        ids["dog_fact"] = add(eng, "Max loves the park.", dog)
        ids["ishaan"], ids["dog"] = ishaan, dog
        assert eng.store.get_entities([uid])[0].aliases == []
        return ids
    finally:
        eng.close()


def test_dry_run_and_real_run_agree_on_a_v030_database(
    tmp_path: Path, cli_env: FakeEmbedder, capsys: Any
) -> None:
    from hearthmem import cli

    ids = v030_database(tmp_path, cli_env)
    assert cli.main(["--data-dir", str(tmp_path), "repair", "--dry-run", "--json"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert list(tmp_path.glob("memory.db.bak-repair-*")) == []
    assert dry["learned"] == {"Ishaan": [ids["name"]], "Max": [ids["nick"]]}
    assert dry["entities"] == [ids["ishaan"]] and dry["facts_moved"] == 2
    assert [h["id"] for h in dry["held"]] == [ids["dog"]]
    assert dry["merges"] == [[ids["dup_from"], ids["from"]]]

    cfg = Config.load(data_dir=tmp_path, env={})
    with HearthEngine(cfg, embedder=cli_env, llm=None) as eng:  # what startup does
        real = eng.repair_self_entity()  # second call: already done
        ents = {e.name: e for e in eng.store.all_entities()}
        assert "Ishaan" not in ents and "Max" in ents
        assert set(eng.self_names()) == {"Ishaan", "Max"}
        assert real.changed is False and [h["id"] for h in real.held] == [ids["dog"]]
        assert eng.store.get_facts([ids["dup_from"]])[0].superseded_by == ids["from"]
        assert eng.store.get_facts([ids["dup_new"]])[0].subject_id == eng.self_entity_id()
        assert eng.store.get_facts([ids["dog_fact"]])[0].subject_id == ids["dog"]
    assert len(list(tmp_path.glob("memory.db.bak-repair-*"))) == 1


def test_cli_dry_run_prints_names_and_entities(
    tmp_path: Path, cli_env: FakeEmbedder, capsys: Any
) -> None:
    from hearthmem import cli

    ids = v030_database(tmp_path, cli_env)
    assert cli.main(["--data-dir", str(tmp_path), "repair", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "would learn 2 name(s)" in out
    assert f"Ishaan  (from fact #{ids['name']})" in out
    assert f"fold entity #{ids['ishaan']} 'Ishaan' (person, 2 current facts)" in out
    assert f"held: entity #{ids['dog']} 'Max' (pet, 1 current facts)" in out
    assert "Review its facts: hearth facts --entity 'Max'" in out  # a pet can't be folded
    assert "would fold 1 entities" in out and "1 held" in out


# ------------------------------------------------------------------ review round 2
#: The owner's live database on 2026-12-14 (from `hearth facts`), no owner_names configured.
LIVE_USER_FACTS = [
    "Ishaan ran a marathon in 2023.",
    "Ishaan is from Seattle.",
    "The user is a senior at CU Boulder.",
]
LIVE_ISHAAN_FACTS = [
    "The user's name is Ishaan.",
    "The user is Ishaan.",
    "The user is a senior at CU Boulder.",
    "The user is from Seattle.",
    "The user ran a marathon in 2023.",
]


def live_database(db_dir: Path, emb: FakeEmbedder) -> dict[str, Any]:
    cfg = Config.load(data_dir=db_dir, env={})
    eng = HearthEngine(cfg, embedder=emb, llm=None, self_repair=False)
    try:
        uid = eng.self_entity_id()
        own = [add(eng, t, uid) for t in LIVE_USER_FACTS]
        ishaan = eng.store.upsert_entity("Ishaan", "person")
        dups = [add(eng, t, ishaan) for t in LIVE_ISHAAN_FACTS]
        return {"own": own, "dups": dups, "ishaan": ishaan}
    finally:
        eng.close()


def test_live_database_shape_is_repaired_without_owner_names(
    tmp_path: Path, cli_env: FakeEmbedder, capsys: Any
) -> None:
    from hearthmem import cli

    live = live_database(tmp_path, cli_env)
    assert cli.main(["--data-dir", str(tmp_path), "repair", "--dry-run", "--json"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["learned"] == {"Ishaan": [live["dups"][0]]}  # filed under "Ishaan" itself
    assert dry["entities"] == [live["ishaan"]] and dry["facts_moved"] == 5 and dry["held"] == []
    planned = sorted(map(tuple, dry["merges"]))

    cfg = Config.load(data_dir=tmp_path, env={})
    with HearthEngine(cfg, embedder=cli_env, llm=None) as eng:  # the first v0.3.1 start
        uid = eng.self_entity_id()
        assert entity_named(eng, "Ishaan") is None
        assert eng.self_names() == ("Ishaan",)
        merged = sorted(
            (f.id, f.superseded_by)
            for f in eng.store.get_facts(live["dups"])
            if f.superseded_by is not None
        )
        assert merged == planned and len(merged) == 3  # senior, Seattle, marathon
        for f in eng.store.get_facts(live["dups"]):  # the live four (and the name fact)
            assert f.superseded_by is not None or (f.is_current and f.subject_id == uid)
        assert {f.subject_id for f in eng.store.all_facts(current_only=True)} == {uid}
    assert len(list(tmp_path.glob("memory.db.bak-repair-*"))) == 1


def test_stated_name_on_an_entity_with_another_name_teaches_nothing(make: Any) -> None:
    eng = make(None)
    priya = eng.store.upsert_entity("Priya", "person")
    add(eng, "The user's name is Ishaan.", priya)  # misfiled, but not the v0.3.0 shape
    assert eng.pending_self_names() == {}


def test_other_entities_holding_facts_about_the_user_are_held(make: Any) -> None:
    eng = make(None)
    seattle = eng.store.upsert_entity("Seattle", "place")
    add(eng, "The user is originally from Seattle.", seattle)  # Qwen's subject
    sam = eng.store.upsert_entity("Sam", "person")
    add(eng, "The user works with Sam.", sam)
    plan = eng.repair_self_entity(dry_run=True)
    held = {h["name"]: h for h in plan.held}
    assert set(held) == {"Seattle", "Sam"} and plan.entities == []
    assert "worded about the user" in held["Seattle"]["reason"] and not held["Seattle"]["foldable"]
    assert "isn't known as the user's" in held["Sam"]["reason"] and held["Sam"]["foldable"]
    done = eng.repair_self_entity(fold=[seattle, sam])  # a place is never folded
    assert done.entities == [sam] and [h["name"] for h in done.held] == ["Seattle"]
    assert entity_named(eng, "Seattle") is not None


def test_held_warning_only_when_the_held_set_changes(
    make: Any, caplog: pytest.LogCaptureFixture
) -> None:
    eng = make(None)
    dog = eng.store.upsert_entity("Max", "pet")
    add(eng, "Max loves the park.", dog)
    with caplog.at_level(logging.WARNING, logger="hearthmem.engine"):
        eng.remember("The user goes by Max.", decide=False)  # learns "Max": the dog is held
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
    caplog.clear()

    def warnings() -> list[str]:
        out = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        caplog.clear()
        return out

    with caplog.at_level(logging.INFO, logger="hearthmem.engine"):
        eng.repair_self_entity()  # same held set as when the name was learned
        assert any(r.levelno == logging.INFO and "Max" in r.getMessage() for r in caplog.records)
        assert warnings() == []  # logged at INFO instead
        eng.close()
        caplog.clear()
        eng = make(None)  # a restart: unchanged
        assert warnings() == []
        cat = eng.store.upsert_entity("Max Jr", "pet", aliases=["Max"])
        add(eng, "Max Jr chases mice.", cat)
        eng.repair_self_entity()  # a new held entity: warn again
        assert len(warnings()) == 2
        eng.repair_self_entity()
        assert warnings() == []


# ------------------------------------------------------------------ quieter repair (v0.3.2)
@pytest.mark.parametrize(
    ("entity", "text", "own"),
    [
        ("soundbar", "The user's soundbar is linked to their TV.", True),
        ("soundbar", "The user's soundbar sits under the TV.", True),
        ("soundbar", "The user's soundbar's remote is lost.", True),
        ("Seattle", "The user is from Seattle.", False),
        ("Seattle", "The user's Seattle apartment is small.", False),
        ("Seattle", "The user's favorite city is Seattle.", False),
        ("name", "The user's name is Oskar.", False),
    ],
)
def test_about_possession(entity: str, text: str, own: bool) -> None:
    from hearthmem.identity import is_about_possession

    assert is_about_possession(text, [entity]) is own


def test_possession_filed_under_itself_is_not_held(make: Any) -> None:
    eng = make()
    bar = eng.store.upsert_entity("soundbar", "device", ["sound bar"])
    add(eng, "The user's soundbar is linked to their TV.", bar)
    add(eng, "The user's sound bar is black.", bar)
    seattle = eng.store.upsert_entity("Seattle", "place")
    add(eng, "The user is from Seattle.", seattle)
    assert [h["name"] for h in eng.repair_self_entity(dry_run=True).held] == ["Seattle"]
    # only the report changed: the fact is still worded about the user for everyone else
    assert is_about_user("The user's soundbar is linked to their TV.")
    # one fact that is about the user puts it back on the list
    add(eng, "The user likes watching films.", bar)
    assert {h["name"] for h in eng.repair_self_entity(dry_run=True).held} == {"Seattle", "soundbar"}


def test_empty_leftover_is_not_reported_but_kept(make: Any) -> None:
    eng = make(owner_names=("Oskar",))
    left = eng.store.upsert_entity("Oskar", "thing")
    assert eng.repair_self_entity().held == []
    assert entity_named(eng, "Oskar").id == left
    # with any fact, even an ended one, it is worth a look again
    fid = add(eng, "Oskar is a robot vacuum.", left)
    eng.store.retract(fid, "gone")
    assert [h["id"] for h in eng.repair_self_entity(dry_run=True).held] == [left]


def test_empty_leftover_with_a_relation_is_reported(make: Any) -> None:
    eng = make(owner_names=("Oskar",))
    left = eng.store.upsert_entity("Oskar", "thing")
    eng.store.upsert_relation(eng.self_entity_id(), "owns", left)
    assert [h["id"] for h in eng.repair_self_entity(dry_run=True).held] == [left]


def test_live_shaped_database_holds_nothing(make: Any, caplog: pytest.LogCaptureFixture) -> None:
    """The shape of the live install: facts about the user, a possession with its own fact, and
    an empty entity left over under the user's name."""
    eng = make(owner_names=("Oskar",))
    for text in ("The user's name is Oskar.", "The user is from Tallinn.", "The user rows."):
        eng.remember(text, decide=False)
    bar = eng.store.upsert_entity("soundbar", "device")
    add(eng, "The user's soundbar is linked to their TV.", bar)
    eng.store.upsert_relation(bar, "linked_to", eng.store.upsert_entity("TV", "device"))
    eng.store.upsert_entity("Oskar", "thing")
    with caplog.at_level(logging.INFO, logger="hearthmem.engine"):
        report = eng.repair_self_entity()
    assert report.held == [] and not report.changed and report.backup is None
    assert "left alone" not in caplog.text
