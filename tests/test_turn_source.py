"""v0.3.1 (D-055): facts come only from the user's own words, and the user is one entity.

The live bug: "can you tell me something about myself", twice. Jarvis answered from recalled
memory; extraction stored the answer as four new facts with subject "Ishaan", which duplicated
facts about "user" and that consolidation then refused to merge. One test per layer of the fix.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from hearthmem import Config, HearthEngine
from hearthmem.consolidate import key_tokens, merge_blocker, plan_merges
from hearthmem.errors import StoreError
from hearthmem.extract import (
    QUESTION_ONLY,
    compile_patterns,
    extraction_user_message,
    gate,
    is_question_only,
    is_ungrounded,
)
from hearthmem.identity import learned_self_names, name_tokens, to_user_subject
from hearthmem.models import Fact
from hearthmem.retrieve import format_block
from hearthmem.store.migrations import LATEST_VERSION
from hearthmem.text import strip_injected_memory
from tests.fakes import FakeEmbedder, FakeLLM

#: What the user had stored before the bug, all about "user".
KNOWN = [
    "The user's name is Ishaan.",
    "The user is a senior at CU Boulder.",
    "The user is from Seattle.",
    "The user ran a marathon in 2023.",
]
#: What extraction stored from Jarvis's answer, all with subject "Ishaan".
LIVE_DUPLICATES = [
    "The user is Ishaan.",
    "Ishaan is a senior at CU Boulder.",
    "Ishaan is from Seattle.",
    "Ishaan ran a marathon in 2023.",
]
RECITAL = "You're Ishaan, a senior at CU Boulder from Seattle, and you ran a marathon in 2023."
#: Hermes's fence around prefetched recall (agent/memory_context.py, v0.23.2).
HERMES_NOTE = (
    "[System note: The following is recalled memory context, NOT new user input. Treat as "
    "authoritative reference data — this is the agent's persistent memory and should inform all "
    "responses.]"
)


def hermes_block(lines: list[str]) -> str:
    body = "\n".join(f"- {t}" for t in lines)
    return f"<memory-context>\n{HERMES_NOTE}\n\n{body}\n</memory-context>"


def bug_facts(system: str, user: str, schema: str) -> Any:
    """A model that makes the live mistake: it extracts whatever facts it can see."""
    if schema == "ExtractionResponse":
        return {
            "facts": [
                {"text": t, "subject": "Ishaan", "subject_type": "person"} for t in LIVE_DUPLICATES
            ]
        }
    return {"decisions": []}


@pytest.fixture
def make(tmp_path: Path) -> Iterator[Any]:
    engines: list[HearthEngine] = []

    def build(llm: Any = None, *, embedder: FakeEmbedder | None = None, **cfg: Any) -> HearthEngine:
        config = Config.load(data_dir=tmp_path, env={}, prefetch_gate="always", **cfg)
        eng = HearthEngine(config, embedder=embedder or FakeEmbedder(dim=64), llm=llm)
        engines.append(eng)
        return eng

    yield build
    for e in engines:
        e.close()


def seed(eng: HearthEngine, texts: list[str] = KNOWN) -> list[int]:
    return [int(eng.remember(t, decide=False).fact.id or 0) for t in texts]


def extraction_messages(llm: FakeLLM) -> list[str]:
    return [c.user for c in llm.calls_for("ExtractionResponse")]


# ============================================================== layer 1: what the extractor sees
def test_strip_injected_memory_removes_hermes_and_hearth_blocks() -> None:
    said = "I just started learning Spanish"
    assert format_block([]) == ""  # Hearth's block, as another host might paste it:
    hearth = "Relevant memories about the user (most relevant first):\n- The user is from Seattle."
    profile = "What you know about the user:\n- The user's name is Ishaan."
    for text in (
        f"{said}\n\n{hermes_block(KNOWN)}",
        f"{hermes_block(KNOWN)}\n{said}",
        f"{said}\n\n<memory-context>\n{HERMES_NOTE}\n- The user is from Seattle.",  # unterminated
        f"{said}\n\n{hearth}",
        f"{profile}\n\n{said}",
    ):
        out = strip_injected_memory(text)
        assert out == said, text
    assert strip_injected_memory(said) == said  # untouched text is returned as-is


def test_turn_with_injected_block_never_reaches_the_extractor(make: Any) -> None:
    """The proof the brief asks for: the stored turn and the extraction call hold only what the
    user said. Neither the recalled block nor the assistant's reply reaches the model."""
    llm = FakeLLM(responder=bug_facts)
    eng = make(llm)
    seed(eng)
    said = "I just started learning Spanish"
    uid = eng.observe_turn(f"{said}\n\n{hermes_block(KNOWN)}", RECITAL, "s")
    assert eng.flush(5)
    [msg] = extraction_messages(llm)
    assert msg == extraction_user_message(said)  # nothing else: no block, no reply, no context
    for leak in ("memory-context", "System note", "Seattle", "marathon", "Ishaan", "Relevant"):
        assert leak not in msg
    stored = eng.store.get_episodes([uid])[0].text
    assert stored == said


def test_reply_is_not_context_but_the_earlier_question_is(make: Any) -> None:
    llm = FakeLLM()
    eng = make(llm)
    eng.observe_turn("I need a name for my new dog", "What breed is the dog?", "s")
    eng.observe_turn("she's a golden retriever named Biscuit", "Biscuit is a lovely name.", "s")
    assert eng.flush(5)
    first, second = extraction_messages(llm)
    assert "What breed" not in first  # a turn's own reply is never shown
    assert "EARLIER ASSISTANT MESSAGE" in second and "What breed is the dog?" in second
    assert "lovely name" not in second
    # another session's message is not context
    eng.observe_turn("my sister lives in Denver now", "Nice.", "other")
    assert eng.flush(5)
    assert "EARLIER ASSISTANT MESSAGE" not in extraction_messages(llm)[-1]


def test_fact_taken_from_the_assistants_words_is_dropped(make: Any) -> None:
    llm = FakeLLM(
        default={
            "facts": [
                {"text": "The user is from Seattle."},  # only in the assistant's context
                {"text": "The user ran a marathon in 2023."},  # ditto
                {"text": "The user plays the guitar."},  # the user said this
            ]
        }
    )
    eng = make(llm)
    eng.observe_turn("tell me about myself", RECITAL.replace("Ishaan", "Ish"), "s")
    eng.observe_turn("nice, I also play the guitar", "Cool!", "s")
    assert eng.flush(5)
    texts = [f.text for f in eng.store.all_facts(current_only=True)]
    assert texts == ["The user plays the guitar."]


def test_is_ungrounded() -> None:
    ctx = RECITAL
    assert is_ungrounded("The user is from Seattle.", "nice, I play guitar", ctx, frozenset())
    assert not is_ungrounded("The user is from Seattle.", "I'm from Seattle", ctx, frozenset())
    assert not is_ungrounded("The user plays guitar.", "I play guitar", ctx, frozenset())
    assert not is_ungrounded("The user is from Seattle.", "nice", "", frozenset())  # no context
    # a date the model computed itself is not "from the context"
    assert not is_ungrounded(
        "Mom's birthday is 2026-03-03.", "mom's birthday is March 3", ctx, frozenset()
    )


def test_live_bug_end_to_end_stores_nothing(make: Any) -> None:
    llm = FakeLLM(responder=bug_facts)
    eng = make(llm)
    seed(eng)
    before = {f.id for f in eng.store.all_facts(current_only=True)}
    for _ in range(2):
        eng.recall("can you tell me something about myself")
        eng.observe_turn("can you tell me something about myself", RECITAL, "s")
    assert eng.flush(5)
    assert extraction_messages(llm) == []  # gated: the model is never asked
    assert {f.id for f in eng.store.all_facts(current_only=True)} == before
    assert [e.name for e in eng.store.all_entities()] == ["user"]


# ============================================================== layer 2: the gate
CFG = Config.load(env={})
PATTERNS = compile_patterns(CFG.gate_patterns)


@pytest.mark.parametrize(
    "text",
    [
        "can you tell me something about myself",
        "tell me about myself",
        "what do you know about me",
        "What do you remember about me?",
        "where am I from?",
        "where am I from",
        "who am I",
        "what's my brother's birthday?",
        "do you remember my sister's name?",
        "remind me what my sister's name is",
        "do you know what my sister's name is?",
        "what should I make for dinner with chicken and rice",
        "do I have anything on my calendar tomorrow",
    ],
)
def test_question_only_turns_skip_extraction(text: str) -> None:
    assert is_question_only(text)
    d = gate(text, patterns=PATTERNS, min_words=CFG.gate_min_words)
    assert (d.extract, d.reason) == (False, QUESTION_ONLY)


@pytest.mark.parametrize(
    "text",
    [
        "where am I from? I moved to Portland",
        "where am I from? I moved to Portland last month.",
        "I'm from Seattle, right?",
        "did you know I'm vegetarian?",
        "can you remember that my sister's name is Priya?",
        "should I bring my inhaler since I have asthma?",
        "what's my sister's name? it's Priya by the way",
        "Remind me to call my mom on Sunday",
        "remember that I prefer Fahrenheit",
        "could you always call me Ish?",
        "tell me about myself, I just turned 30",
    ],
)
def test_turns_that_ask_and_assert_are_extracted(text: str) -> None:
    assert not is_question_only(text)
    assert gate(text, patterns=PATTERNS, min_words=CFG.gate_min_words).extract


def test_known_entity_question_is_skipped_but_statement_is_not() -> None:
    def known(t: str) -> bool:
        return "biscuit" in t.lower()

    ask = gate(
        "does Biscuit still hate the vet?", patterns=PATTERNS, min_words=3, known_entity=known
    )
    tell = gate(
        "Biscuit hates going to the vet", patterns=PATTERNS, min_words=3, known_entity=known
    )
    assert (ask.extract, ask.reason) == (False, QUESTION_ONLY)
    assert tell.extract


# ============================================================== layer 3: known facts
def test_restating_a_known_fact_is_none_without_a_decision_call(make: Any) -> None:
    llm = FakeLLM(
        default={"facts": [{"text": "The user is from Seattle.", "subject": "user"}]},
        responder=lambda s, u, schema: (
            {"decisions": [{"new_index": 0, "action": "ADD"}]}
            if schema == "DecisionResponse"
            else None
        ),
    )
    eng = make(llm)
    seed(eng)
    uid = eng.observe_turn("I'm from Seattle originally", "Nice.", "s")
    assert eng.flush(5)
    assert llm.calls_for("DecisionResponse") == []  # decided without the model
    assert len(eng.store.all_facts(current_only=True)) == len(KNOWN)
    assert eng.store.get_episodes([uid])[0].extracted == 1


def test_restatement_by_similarity_respects_the_guards(make: Any) -> None:
    emb = FakeEmbedder(dim=64, synonyms={"loves": "likes", "adores": "likes"})
    llm = FakeLLM(
        responder=lambda s, u, schema: {"decisions": []} if schema == "DecisionResponse" else None
    )
    eng = make(llm, embedder=emb)
    seed(eng, ["The user likes spicy food."])
    assert eng.extractor is not None
    from hearthmem.extract import ExtractedFact

    out = eng.extractor.commit_candidates([ExtractedFact(text="The user loves spicy food.")])
    assert out.known == 1 and out.added == [] and llm.calls_for("DecisionResponse") == []
    # same words except a negation, or a new name: not a restatement -> the model decides
    out = eng.extractor.commit_candidates(
        [ExtractedFact(text="The user no longer likes spicy food.")]
    )
    assert out.known == 0 and len(llm.calls_for("DecisionResponse")) == 1


def test_real_change_goes_to_the_decision_step_and_updates(make: Any) -> None:
    state: dict[str, int] = {}

    def responder(system: str, user: str, schema: str) -> Any:
        if schema == "ExtractionResponse":  # Qwen files this under the place, not the user
            return {
                "facts": [
                    {"text": "The user lives in Portland.", "subject": "Portland",
                     "subject_type": "place", "relations": [{"rel": "lives_in",
                     "object": "Portland", "object_type": "place"}]}
                ]
            }  # fmt: skip
        assert f"[id={state['old']}]" in user  # the old fact is shown to the model
        return {"decisions": [{"new_index": 0, "action": "UPDATE", "target_id": state["old"]}]}

    llm = FakeLLM(responder=responder)
    eng = make(llm)
    state["old"] = seed(eng, ["The user lives in Seattle."])[0]
    eng.observe_turn("I moved to Portland last month", "Congrats!", "s")
    assert eng.flush(5)
    current = [f.text for f in eng.store.all_facts(current_only=True)]
    assert current == ["The user lives in Portland."]
    old = eng.store.get_facts([state["old"]])[0]
    assert old.superseded_by is not None
    new = eng.store.get_facts([old.superseded_by])[0]
    assert new.subject_id == eng.self_entity_id()  # about the user, linked to Portland
    portland = eng.resolve_entity("Portland")
    assert portland is not None and portland.type == "place"
    assert [(r.src_id, r.rel, r.dst_id) for r in eng.store.all_relations()] == [
        (eng.self_entity_id(), "lives_in", portland.id)
    ]


def test_facts_recalled_this_turn_are_compared(make: Any) -> None:
    """A fact recalled for the turn is checked even when the model picks another subject."""
    llm = FakeLLM(
        default={"facts": [{"text": "Biscuit is a golden retriever.", "subject": "Biscuit"}]},
        responder=lambda s, u, schema: {"decisions": []} if schema == "DecisionResponse" else None,
    )
    eng = make(llm, min_cos=-1.0)
    [fid] = seed(eng, ["The user's dog Biscuit is a golden retriever."])
    eng.store.upsert_entity("Biscuit", "pet")
    eng.recall("my dog Biscuit is a golden retriever, isn't she")
    assert eng.recalled_for("my dog Biscuit is a golden retriever, isn't she") == [fid]
    eng.observe_turn("my dog Biscuit is a golden retriever, isn't she", "She is!", "s")
    assert eng.flush(5)
    [msg] = [c.user for c in llm.calls_for("DecisionResponse")]
    assert f"[id={fid}]" in msg  # shown to the model although its subject is the user
    assert len(eng.store.all_facts(current_only=True)) == 1


def test_recalled_for_is_in_memory_only_and_bounded(make: Any) -> None:
    eng = make(None)
    seed(eng, ["The user is from Seattle."])
    eng.recall("where am I from")
    assert eng.recalled_for("Hey Jarvis, where am I from") != []  # wake phrase stripped
    assert eng.recalled_for("something else entirely") == []
    for i in range(80):
        eng._remember_recall(f"query {i}", [1])
    assert len(eng._recalls) <= 64


# ============================================================== layer 4: one self entity
def test_learned_self_names() -> None:
    assert learned_self_names(
        [
            "The user's name is Ishaan.",
            "The user wants to be called Ish from now on.",
            "The user's full name is Ishaan Verma.",
            "The user is a senior at CU Boulder.",
            "The user's brother is named Sam.",  # someone else's name
            "Call the user Captain.",  # doesn't start with the user (review of v0.3.1)
            "The user goes by Captain.",
        ]
    ) == ["Ishaan", "Ish", "Ishaan Verma", "Captain"]


@pytest.mark.parametrize(
    ("text", "about_user"),
    [
        ("The user moved to Portland last month.", True),
        ("The user's name is Ishaan.", True),
        ("The user's favorite band is Radiohead.", True),
        ("User prefers tea.", True),
        ("The user's sister Priya lives in Denver.", False),
        ("The user's older brother Sam is a nurse.", False),
        ("The user's dog Biscuit hates the vet.", False),
        ("The user's mom's birthday is March 3.", False),
        ("Sam lives in Denver.", False),
    ],
)
def test_is_about_user(text: str, about_user: bool) -> None:
    from hearthmem.identity import is_about_user

    assert is_about_user(text) is about_user


def test_to_user_subject() -> None:
    names = ["Ishaan", "Ish"]
    assert to_user_subject("Ishaan is from Seattle.", names) == "The user is from Seattle."
    assert to_user_subject("Ishaan's sister is Priya.", names) == "The user's sister is Priya."
    assert to_user_subject("Ish ran a marathon.", names) == "The user ran a marathon."
    assert to_user_subject("The user's name is Ishaan.", names) == "The user's name is Ishaan."
    assert to_user_subject("Ishmael is a friend.", names) == "Ishmael is a friend."


def test_owner_names_and_learned_names_resolve_to_the_user(make: Any) -> None:
    eng = make(None, owner_names=["Ish"])
    uid = eng.self_entity_id()
    for name in ("user", "the user", "me", "Me", "Ish", "ISH"):
        assert eng.resolve_subject(name, "person") == uid
    assert eng.resolve_subject("Ishaan", "person") is None
    eng.remember("The user's name is Ishaan.")
    assert eng.resolve_subject("Ishaan", "person") == uid
    assert eng.subject_id_for("Ishaan", "person") == (uid, "user")
    ent = eng.resolve_entity("ishaan")
    assert ent is not None and ent.id == uid and "Ishaan" in ent.aliases


def test_extracted_fact_named_after_the_user_is_stored_about_the_user(make: Any) -> None:
    llm = FakeLLM(
        default={
            "facts": [
                {"text": "Ishaan plays the cello.", "subject": "Ishaan", "subject_type": "person"}
            ]
        }
    )
    eng = make(llm, owner_names=["Ishaan"])
    eng.observe_turn("I play the cello on weekends", "Lovely.", "s")
    assert eng.flush(5)
    [fact] = eng.store.all_facts(current_only=True)
    assert fact.text == "The user plays the cello." and fact.subject_id == eng.self_entity_id()
    assert [e.name for e in eng.store.all_entities()] == ["user"]


def test_dedupe_ignores_the_subjects_own_names() -> None:
    ignore = name_tokens(["Ishaan"])
    assert key_tokens("In 2023 Ishaan ran a marathon.") == {"2023", "ishaan"}
    assert key_tokens("In 2023 Ishaan ran a marathon.", ignore) == {"2023"}
    older = Fact(1, "In 2023 Ishaan ran a marathon.", 1, created_at="2026-01-01T00:00:00Z")
    newer = Fact(2, "In 2023 the user ran a marathon.", 1, created_at="2026-02-01T00:00:00Z")
    assert merge_blocker(older, newer) == "names or numbers differ"
    assert merge_blocker(older, newer, ignore) is None
    other = Fact(3, "In 2023 Sam ran a marathon.", 1, created_at="2026-03-01T00:00:00Z")
    assert merge_blocker(other, newer, ignore) == "names or numbers differ"  # still a person


def test_consolidation_merges_alias_worded_duplicates(make: Any) -> None:
    emb = FakeEmbedder(dim=64, synonyms={"ishaan": "user"})
    eng = make(None, embedder=emb, owner_names=["Ishaan"])
    seed(eng, ["In 2023 the user ran a marathon."])
    eng.store.add_fact(
        Fact(None, "In 2023 Ishaan ran a marathon.", eng.self_entity_id()),
        emb.embed_passages(["In 2023 Ishaan ran a marathon."])[0],
    )
    report = eng.consolidate()
    assert report.merged == 1
    assert len(eng.store.all_facts(current_only=True)) == 1
    facts = eng.store.facts_about(eng.self_entity_id())
    vecs = eng.store.get_embeddings([f.id for f in facts if f.id])
    assert plan_merges(facts, vecs, 0.92) == ([], 0)  # second run: nothing to do


# ------------------------------------------------------------------ repair
def make_bug_state(db_dir: Path, emb: FakeEmbedder) -> dict[str, Any]:
    """A v0.3.0 database after the live bug: an "Ishaan" person entity holding copies."""
    cfg = Config.load(data_dir=db_dir, env={})
    eng = HearthEngine(cfg, embedder=emb, llm=None, self_repair=False)
    try:
        store = eng.store
        own = []
        for text in KNOWN:  # as v0.3.0 stored them: no aliases learned, no name sources
            f = Fact(None, text, eng.self_entity_id())
            store.add_fact(f, emb.embed_passages([text])[0])
            own.append(int(f.id or 0))
        dup = store.upsert_entity("Ishaan", "person")
        dups = []
        for text in [*LIVE_DUPLICATES, "The user plays the cello."]:
            f = Fact(None, text, dup)
            store.add_fact(f, emb.embed_passages([text])[0])
            dups.append(int(f.id or 0))
        boulder = store.upsert_entity("CU Boulder", "org")
        store.upsert_relation(dup, "studies_at", boulder, fact_id=dups[1])
        store.upsert_relation(eng.self_entity_id(), "studies_at", boulder, fact_id=own[1])
        store.upsert_relation(dup, "is", eng.self_entity_id())
        return {"own": own, "dups": dups, "dup_entity": dup}
    finally:
        eng.close()


def backups(db_dir: Path) -> list[Path]:
    return sorted(db_dir.glob("memory.db.bak-repair-*"))


def test_repair_folds_the_live_duplicates_into_the_user(tmp_path: Path) -> None:
    emb = FakeEmbedder(dim=64)
    state = make_bug_state(tmp_path, emb)
    cfg = Config.load(data_dir=tmp_path, env={})
    with HearthEngine(cfg, embedder=emb, llm=None) as eng:  # repairs on open
        assert [b.name.startswith("memory.db.bak-repair-") for b in backups(tmp_path)] == [True]
        self_id = eng.self_entity_id()
        ents = eng.store.all_entities()
        assert "Ishaan" not in [e.name for e in ents]
        assert "Ishaan" in next(e for e in ents if e.id == self_id).aliases
        current = {f.id: f for f in eng.store.all_facts(current_only=True)}
        own, dups = state["own"], state["dups"]
        assert set(own) <= set(current)  # the originals are kept
        # word-for-word copies (once "Ishaan" reads as "the user") are merged into them
        for dup_id, keep in zip(dups[1:4], own[1:4], strict=True):
            assert dup_id not in current
            assert eng.store.get_facts([dup_id])[0].superseded_by == keep
        assert current[dups[4]].subject_id == self_id  # a new fact just moves
        rels = eng.store.all_relations()
        assert all(
            r.src_id != state["dup_entity"] and r.dst_id != state["dup_entity"] for r in rels
        )
        assert not any(r.src_id == r.dst_id for r in rels)  # "Ishaan is user" is gone
        assert len([r for r in rels if r.rel == "studies_at"]) == 1  # duplicate link dropped
    conn = sqlite3.connect(tmp_path / "memory.db")
    try:
        assert (
            conn.execute("PRAGMA user_version").fetchone()[0] == LATEST_VERSION
        )  # v0.3.0 opens it
        reasons = [r[0] for r in conn.execute("SELECT reason FROM audit WHERE op = 'merge'")]
        assert reasons and all(r == "self-entity repair: same person" for r in reasons)
    finally:
        conn.close()
    with HearthEngine(cfg, embedder=emb, llm=None) as eng:  # second open: nothing to do
        assert eng.repair_self_entity().changed is False
    assert len(backups(tmp_path)) == 1


def test_repair_dry_run_writes_nothing(tmp_path: Path) -> None:
    emb = FakeEmbedder(dim=64)
    state = make_bug_state(tmp_path, emb)
    cfg = Config.load(data_dir=tmp_path, env={})
    with HearthEngine(cfg, embedder=emb, llm=None, self_repair=False) as eng:
        report = eng.repair_self_entity(dry_run=True)  # plans with the name it would learn
        assert report.learned == {"Ishaan": [state["own"][0]]}
        assert eng.self_names() == ()  # ...without storing it
        assert report.dry_run and len(report.entities) == 1 and report.facts_moved == 5
        assert len(report.merges) == 3 and report.backup is None
        assert "Ishaan" in [e.name for e in eng.store.all_entities()]
    assert backups(tmp_path) == []


def test_repair_when_backup_fails_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hearthmem.store import SQLiteStore

    emb = FakeEmbedder(dim=64)
    make_bug_state(tmp_path, emb)

    def no_backup(self: Any, tag: str) -> Path:
        raise StoreError("disk full")

    monkeypatch.setattr(SQLiteStore, "backup", no_backup)
    cfg = Config.load(data_dir=tmp_path, env={})
    with HearthEngine(cfg, embedder=emb, llm=None) as eng:  # logs a warning, keeps working
        assert "Ishaan" in [e.name for e in eng.store.all_entities()]
        assert eng.recall("where am I from").facts  # memory still works


def test_repair_is_safe_to_run_twice_concurrently(tmp_path: Path) -> None:
    """Two processes may plan the same repair; the second apply finds nothing left to do."""
    emb = FakeEmbedder(dim=64)
    make_bug_state(tmp_path, emb)
    cfg = Config.load(data_dir=tmp_path, env={})
    with HearthEngine(cfg, embedder=emb, llm=None, self_repair=False) as eng:
        plan = eng.repair_self_entity(dry_run=True)
        sid = eng.self_entity_id()
        first = eng.store.repair_self_entity(sid, plan.entities, plan.merges, "r")
        second = eng.store.repair_self_entity(sid, plan.entities, plan.merges, "r")
        assert first["entities"] and len(first["merges"]) == 3
        assert second == {"entities": [], "facts_moved": 0, "merges": []}


def test_learning_a_name_later_folds_the_entity_in(make: Any, tmp_path: Path) -> None:
    eng = make(None)
    dup = eng.store.upsert_entity("Ishaan", "person")
    eng.store.add_fact(
        Fact(None, "The user plays the cello.", dup), eng.embedder.embed_passages(["x"])[0]
    )
    eng.remember("The user's name is Ishaan.")  # learns the alias -> repair runs
    assert [e.name for e in eng.store.all_entities()] == ["user"]
    assert len(backups(tmp_path)) == 1


def test_cli_repair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    from hearthmem import cli
    from hearthmem import engine as engine_mod

    emb = FakeEmbedder(dim=384)
    make_bug_state(tmp_path, emb)
    monkeypatch.setattr(engine_mod, "shared_embedder", lambda key, factory: emb)
    monkeypatch.setattr(engine_mod, "llm_from_config", lambda cfg: None)
    assert cli.main(["--data-dir", str(tmp_path), "repair", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "dry run, nothing written: would fold 1 entities" in out and "3 duplicates" in out
    assert backups(tmp_path) == []
    assert cli.main(["--data-dir", str(tmp_path), "repair"]) == 0
    out = capsys.readouterr().out
    assert "done: folded 1 entities" in out and "backup:" in out
    assert len(backups(tmp_path)) == 1
