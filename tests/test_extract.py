"""Write path (v0.2): gate, extraction, decisions, observe_turn, profile, read gate."""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from hearthmem import Config, HearthEngine
from hearthmem.bench import load_eval
from hearthmem.extract import (
    DEFAULT_GATE_PATTERNS,
    Decision,
    ExtractedFact,
    Extractor,
    compile_patterns,
    decision_user_message,
    extraction_user_message,
    gate,
)
from hearthmem.models import Fact
from tests.conftest import FIXED_NOW
from tests.fakes import FakeEmbedder, FakeLLM

PATTERNS = compile_patterns(DEFAULT_GATE_PATTERNS)


def episode_state(e: HearthEngine, episode_id: int) -> int:
    """episodes.extracted: 0 pending, 1 done, 2 skipped by the gate."""
    conn = sqlite3.connect(e.config.resolved_db_path)
    try:
        return int(
            conn.execute("SELECT extracted FROM episodes WHERE id = ?", (episode_id,)).fetchone()[0]
        )
    finally:
        conn.close()


def make_engine(tmp_path: Path, llm: Any, **cfg: Any) -> HearthEngine:
    config = Config.load(data_dir=tmp_path, env={}, vector_backend="numpy", **cfg)
    return HearthEngine(config, embedder=FakeEmbedder(dim=64), llm=llm, clock=lambda: FIXED_NOW)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def eng(tmp_path: Path, fake_llm: FakeLLM) -> Iterator[HearthEngine]:
    e = make_engine(tmp_path, fake_llm)
    yield e
    e.close()


# ---------------------------------------------------------------- gate
@pytest.mark.parametrize(
    "text",
    [
        "Hey Jarvis, turn off the kitchen lights",
        "turn the living room lights on please",
        "what time is it",
        "set a timer for ten minutes please",
        "what's the weather like tomorrow in town",
        "turn the volume down a bit please",
        "play some jazz in the living room",
        "thanks, that's really helpful",
        "lock the front door now please",
        "The weather is nice today outside",  # no personal reference
    ],
)
def test_gate_skips(text: str) -> None:
    clean = re.sub(r"(?i)^hey jarvis,?\s*", "", text)
    assert not gate(clean, patterns=PATTERNS, min_words=4).extract


@pytest.mark.parametrize(
    "text",
    [
        "I moved to Denver last month",
        "My sister Priya just got a puppy",
        "please keep your answers short, I'm driving",
        "We are going to Lisbon in December",
        "the dentist said Biscuit needs a cleaning",  # proper noun mid-sentence
    ],
)
def test_gate_extracts(text: str) -> None:
    assert gate(text, patterns=PATTERNS, min_words=4).extract


def test_gate_known_entity_at_sentence_start() -> None:
    text = "Biscuit hates going to the vet"
    assert not gate(text, patterns=PATTERNS, min_words=4).extract
    assert gate(text, patterns=PATTERNS, min_words=4, known_entity=lambda t: "Biscuit" in t).extract


def test_device_commands_make_no_llm_call(eng: HearthEngine, fake_llm: FakeLLM) -> None:
    """HANDOFF §13: 'turn off the kitchen lights' and 'what time is it' skip the LLM."""
    for text in ("turn off the kitchen lights", "what time is it"):
        uid = eng.observe_turn(text, "Done.", "s1")
        assert eng.flush(5)
        assert episode_state(eng, uid) == 2
    assert fake_llm.calls == []


# ---------------------------------------------------------------- non-blocking
def test_observe_turn_never_waits_for_extraction(tmp_path: Path) -> None:
    """HANDOFF §13: observe_turn returns at once even when the LLM takes 2 s."""
    started = threading.Event()
    llm = FakeLLM(delay_s=2.0, responder=lambda s, u, n: started.set())
    with make_engine(tmp_path, llm) as e:
        t0 = time.perf_counter()
        e.observe_turn("I moved to Denver last month", "Congrats on the move!", "s1")
        elapsed = time.perf_counter() - t0
        assert started.wait(5)  # extraction really is running in the background...
        assert elapsed < 0.25, f"observe_turn took {elapsed * 1000:.1f} ms"  # ...and we didn't wait
        assert e.flush(10)


# ---------------------------------------------------------------- the v0.2 acceptance script
EXTRACTIONS: dict[str, list[dict[str, Any]]] = {
    "I live in Boulder": [{"text": "The user lives in Boulder, Colorado.", "kind": "attribute"}],
    "My dog Biscuit is a golden retriever": [
        {
            "text": "The user's dog is named Biscuit.",
            "kind": "relationship",
            "relations": [{"rel": "owns", "object": "Biscuit", "object_type": "pet"}],
        },
        {"text": "Biscuit is a golden retriever.", "subject": "Biscuit", "subject_type": "pet"},
    ],
    "learning to play the cello": [{"text": "The user is learning to play the cello."}],
    "keep your answers short": [
        {"text": "The user wants short spoken answers.", "kind": "instruction"}
    ],
    "I work as a nurse": [{"text": "The user works as a nurse at Boulder Community Hospital."}],
    "My brother Sam lives in Seattle": [
        {
            "text": "The user's brother Sam lives in Seattle.",
            "kind": "relationship",
            "relations": [{"rel": "sibling_of", "object": "Sam", "object_type": "person"}],
        },
    ],
    "I moved to Denver": [{"text": "The user lives in Denver, Colorado.", "valid_from": "2026-10"}],
    "allergic to shellfish": [{"text": "The user is allergic to shellfish."}],
    "play the cello anymore": [{"text": "The user no longer plays the cello."}],
    "oat milk lattes": [{"text": "The user likes oat milk lattes.", "kind": "preference"}],
}

SCRIPT = [
    ("Hey Jarvis, turn off the kitchen lights", "Done."),
    ("what time is it", "It's 7:42."),
    ("I live in Boulder, Colorado by the way", "Nice, I'll remember that."),
    ("My dog Biscuit is a golden retriever", "Golden retrievers are great."),
    ("set a timer for ten minutes", "Timer set."),
    ("I'm learning to play the cello these days", "That's a beautiful instrument."),
    ("thanks, that's really helpful", "Anytime."),
    ("Please keep your answers short, I'm usually driving", "Will do."),
    ("what's the weather like tomorrow", "Sunny, 54 degrees."),
    ("I work as a nurse at Boulder Community Hospital", "That's important work."),
    ("My brother Sam lives in Seattle", "Got it."),
    ("play some jazz in the living room", "Playing jazz."),
    ("I moved to Denver last month", "Congrats on the move!"),
    ("turn the volume down", "Volume lowered."),
    ("I'm allergic to shellfish", "Noted, I'll keep that in mind."),
    ("I don't play the cello anymore, I quit", "Sorry to hear that."),
    ("good morning Jarvis", "Good morning!"),
    ("I really like oat milk lattes in the morning", "Sounds tasty."),
    ("My dog Biscuit is a golden retriever, did I tell you?", "You did!"),
    ("lock the front door", "Front door locked."),
]


def scripted_responder(system: str, user: str, schema: str) -> Any:
    if schema == "ExtractionResponse":
        for key, facts in EXTRACTIONS.items():
            if key in user:
                return {"facts": facts}
        return {"facts": []}
    # DecisionResponse: parse "NEW FACT i: text" / "EXISTING [id=N]: text" blocks
    decisions = []
    for block in re.split(r"(?=NEW FACT \d+:)", user):
        m = re.match(r"NEW FACT (\d+): (.*)", block)
        if not m:
            continue
        idx, new = int(m.group(1)), m.group(2).strip()
        existing = [
            (int(i), t.strip()) for i, t in re.findall(r"EXISTING \[id=(\d+)\]: (.*)", block)
        ]
        action, target = "ADD", None
        for fid, text in existing:
            if text == new:
                action, target = "NONE", None
                break
            if "lives in Denver" in new and "lives in Boulder" in text:
                action, target = "UPDATE", fid
            if "no longer plays the cello" in new and "cello" in text:
                action, target = "DELETE", fid
        decisions.append(
            {"new_index": idx, "action": action, "target_id": target, "reason": "script"}
        )
    return {"decisions": decisions}


def test_scripted_20_turn_conversation(tmp_path: Path) -> None:
    """HANDOFF §14 v0.2 acceptance: expected facts, including one update and one retraction."""
    llm = FakeLLM(responder=scripted_responder)
    with make_engine(tmp_path, llm) as e:
        timings = []
        for i, (u, a) in enumerate(SCRIPT):
            t0 = time.perf_counter()
            e.observe_turn(u, a, session_id="script")
            timings.append(time.perf_counter() - t0)
            if i % 5 == 4:
                assert e.flush(10)
        assert e.flush(10)
        assert max(timings) < 0.25  # sync path never waits on the LLM

        user = e.self_entity_id()
        current = {f.text for f in e.store.facts_about(user)}
        assert current == {
            "The user lives in Denver, Colorado.",
            "The user's dog is named Biscuit.",
            "The user wants short spoken answers.",
            "The user works as a nurse at Boulder Community Hospital.",
            "The user's brother Sam lives in Seattle.",
            "The user is allergic to shellfish.",
            "The user likes oat milk lattes.",
        }
        biscuit = e.resolve_entity("Biscuit")
        assert biscuit is not None and biscuit.type == "pet"
        assert [f.text for f in e.store.facts_about(biscuit.id or 0)] == [
            "Biscuit is a golden retriever."
        ]

        # one update: Boulder -> Denver, with history
        timeline = [(f.text, f.is_current) for f in e.timeline("me")]
        assert ("The user lives in Boulder, Colorado.", False) in timeline
        boulder = next(f for f in e.store.timeline(user) if "Boulder, Colorado" in f.text)
        denver = next(f for f in e.store.timeline(user) if "Denver" in f.text)
        assert boulder.superseded_by == denver.id and boulder.valid_to == "2026-10"
        # one retraction: cello is closed, not deleted, and no "no longer" fact was added
        cello = next(f for f in e.store.timeline(user) if "cello" in f.text)
        assert cello.valid_to is not None and cello.superseded_by is None
        assert not any("no longer" in f.text for f in e.store.timeline(user))

        # relations from extraction
        rels = {(r.rel, ent.name) for r, ent in e.store.neighbors(user)}
        assert {("owns", "Biscuit"), ("sibling_of", "Sam")} <= rels

        # the LLM saw only the 11 personal turns, never device commands or chit-chat
        extraction_calls = llm.calls_for("ExtractionResponse")
        assert len(extraction_calls) == 11
        assert not any("kitchen lights" in c.user or "front door" in c.user for c in llm.calls)

        # the profile is rebuilt and puts the instruction first
        profile = e.system_prompt_block()
        assert profile.splitlines()[1] == "- The user wants short spoken answers."
        assert "cello" not in profile and "Boulder, Colorado" not in profile

        # nothing left pending
        assert e.stats()["episodes_pending"] == 0


# ---------------------------------------------------------------- pipeline details
def test_prompts_label_the_assistant_as_context() -> None:
    msg = extraction_user_message("I moved to Denver", "You should try Boulder!")
    assert msg.startswith("USER TURN:\nI moved to Denver")
    assert "context only, never a source of facts" in msg
    dmsg = decision_user_message(
        [ExtractedFact(text="The user lives in Denver.")],
        [[Fact(7, "The user lives in Boulder.", 1)]],
    )
    assert "NEW FACT 0: The user lives in Denver." in dmsg and "EXISTING [id=7]" in dmsg


def test_invalid_decisions_are_dropped(caplog: pytest.LogCaptureFixture) -> None:
    cands = [
        ExtractedFact(text="The user lives in Denver."),
        ExtractedFact(text="The user owns a kayak."),
    ]
    existing = [[Fact(7, "The user lives in Boulder.", 1)], []]
    decisions = [
        Decision(new_index=0, action="UPDATE", target_id=999),  # unknown target
        Decision(new_index=0, action="explode"),  # invalid action
        Decision(new_index=5, action="ADD"),  # unknown index
    ]
    with caplog.at_level(logging.INFO, logger="hearthmem.extract"):
        out = Extractor._validate(decisions, cands, existing)
    assert 0 not in out  # nothing valid for candidate 0: left alone, not guessed
    assert out[1].action == "ADD"  # candidate 1 had nothing similar: plainly new
    assert caplog.text.count("dropping") == 3


def test_llm_failure_leaves_episode_pending_then_recovers(tmp_path: Path) -> None:
    llm = FakeLLM(
        fail_times=1, responses={"Denver": {"facts": [{"text": "The user lives in Denver."}]}}
    )
    with make_engine(tmp_path, llm) as e:
        uid = e.observe_turn("I moved to Denver last month", "Nice!", "s1")
        assert e.flush(5)
        assert episode_state(e, uid) == 0  # still pending
        assert e.extract_pending() == 1
        assert e.flush(5)
        assert episode_state(e, uid) == 1
        assert [f.text for f in e.store.facts_about(e.self_entity_id())] == [
            "The user lives in Denver."
        ]


def test_secrets_never_reach_the_llm_or_the_store(tmp_path: Path) -> None:
    llm = FakeLLM(
        responses={
            "garage": {
                "facts": [
                    {"text": "The user's garage code is 5521."},
                    {"text": "The user has a two-car garage."},
                ]
            },
        }
    )
    with make_engine(tmp_path, llm) as e:
        skipped = e.observe_turn("sk-proj-abcdefghijklmnopqrstuvwxyz123456", "ok", "s1")
        e.observe_turn("My garage door code is 5521 and I have a two-car garage", "Noted.", "s1")
        assert e.flush(5)
        assert episode_state(e, skipped) == 2
        assert all("5521" not in c.user and "sk-proj" not in c.user for c in llm.calls)
        facts = [f.text for f in e.store.facts_about(e.self_entity_id())]
        assert facts == ["The user has a two-car garage."]  # the code-bearing candidate was dropped


def test_remember_uses_decision_step_when_llm_configured(tmp_path: Path) -> None:
    def responder(system: str, user: str, schema: str) -> Any:
        if schema == "DecisionResponse":
            target = re.search(r"EXISTING \[id=(\d+)\]: The user lives in Boulder", user)
            if target and "Denver" in user:
                return {
                    "decisions": [
                        {"new_index": 0, "action": "UPDATE", "target_id": int(target.group(1))}
                    ]
                }
            return {"decisions": [{"new_index": 0, "action": "ADD"}]}
        return None

    with make_engine(tmp_path, FakeLLM(responder=responder)) as e:
        assert e.remember("The user lives in Boulder.").action == "added"
        res = e.remember("The user lives in Denver.")
        assert res.action == "updated" and res.fact.text == "The user lives in Denver."
        assert e.remember("The user likes tea.", decide=False).action == "added"


def test_profile_is_deterministic_and_bounded(eng: HearthEngine) -> None:
    eng.remember("Likes jazz.", kind="preference", decide=False)
    eng.remember("Keep answers short.", kind="instruction", decide=False)
    eng.remember("Lives in Denver.", decide=False)
    eng.remember("Went to Lisbon in 2024.", kind="event", decide=False)  # not a profile kind
    eng.remember("Sam is a software engineer.", subject="Sam", decide=False)  # not about the user
    assert eng.system_prompt_block().splitlines() == [
        "What you know about the user:",
        "- Keep answers short.",
        "- Likes jazz.",
        "- Lives in Denver.",
    ]
    for i in range(80):
        eng.remember(f"Owns vintage record number {i} from the collection.", decide=False)
    assert len(eng.rebuild_profile(max_tokens=100)) <= 100 * 4 + 40
    fid = eng.store.find_fact("Keep answers short.", eng.self_entity_id())
    assert fid is not None
    eng.forget([fid])
    assert "Keep answers short." not in eng.system_prompt_block()


def test_forget_redacts_the_paired_assistant_turn(tmp_path: Path) -> None:
    secret = "zanzibarquokka"
    llm = FakeLLM(
        responses={secret: {"facts": [{"text": f"The user's childhood nickname was {secret}."}]}}
    )
    with make_engine(tmp_path, llm) as e:
        uid = e.observe_turn(f"My childhood nickname was {secret}", f"Got it, {secret}!", "s1")
        other = e.observe_turn("I live in Denver these days", "Nice.", "s1")
        assert e.flush(5)
        fid = e.store.find_fact(f"The user's childhood nickname was {secret}.", e.self_entity_id())
        assert fid is not None
        e.forget([fid])
        conn = sqlite3.connect(e.config.resolved_db_path)
        texts = dict(conn.execute("SELECT id, text FROM episodes").fetchall())
        conn.close()
        assert texts[uid] == texts[uid + 1] == "[forgotten]"
        assert texts[other] == "I live in Denver these days" and texts[other + 1] == "Nice."


# ---------------------------------------------------------------- read gate (D-029)
def test_personal_prefetch_gate(tmp_path: Path) -> None:
    with make_engine(tmp_path, None) as e:  # prefetch_gate defaults to "personal"
        e.remember("The user's dog is named Biscuit.", decide=False)
        e.remember("Sam lives in Seattle.", subject="Sam", subject_type="person", decide=False)
        calls = e.embedder.query_calls  # type: ignore[attr-defined]
        for q in ("what time is it", "tell a joke about dogs", "how many ounces in a cup"):
            r = e.recall(q)
            assert r.facts == [] and r.block == "" and "gate" in r.timings_ms
        assert e.embedder.query_calls == calls  # type: ignore[attr-defined]  # gated before embedding
        assert e.recall("what's my dog's name").facts
        assert e.recall("where does Sam live these days").facts  # known entity, no first person
        assert e.search("dog name")  # tools are never gated


def test_relative_cutoff(tmp_path: Path) -> None:
    with make_engine(
        tmp_path, None, prefetch_gate="always", min_cos=-1.0, min_cos_keyword=-1.0
    ) as e:
        e.remember("The user likes tea.", decide=False)
        e.remember("The user owns a red bicycle.", decide=False)
        assert len(e.recall("does the user like tea").facts) == 2
        e.retriever.config = e.config = e.config.merged({"max_cos_drop": 0.05})
        assert [sf.fact.text for sf in e.recall("does the user like tea").facts] == [
            "The user likes tea."
        ]


def test_local_eval_file_is_merged(tmp_path: Path) -> None:
    base = tmp_path / "recall_eval.jsonl"
    base.write_text(
        '{"type": "fact", "id": "a", "text": "A."}\n{"type": "query", "query": "q", "expected": ["a"]}\n'
    )
    assert len(load_eval(base, include_local=True).facts) == 1
    (tmp_path / "recall_eval.local.jsonl").write_text(
        '// my own queries\n{"type": "fact", "id": "b", "text": "B."}\n{"type": "query", "query": "r", "expected": []}\n'
    )
    merged = load_eval(base, include_local=True)
    assert [f["id"] for f in merged.facts] == ["a", "b"] and len(merged.queries) == 2
    assert (
        len(load_eval(base).facts) == 1
    )  # off by default (the slow test's floors stay reproducible)
    (tmp_path / "recall_eval.local.jsonl").write_text(
        '{"type": "fact", "id": "a", "text": "dup"}\n'
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_eval(base, include_local=True)


# ---------------------------------------------------------------- labeled gate set (D-032)
GATE_EVAL = Path(__file__).parent / "data" / "gate_eval.jsonl"


def test_gate_on_labeled_turns() -> None:
    """Review must-fix 1: no personal statement may be dropped; at most one wasted LLM call."""
    import json

    from hearthmem.text import WakePhrases

    rows = [
        json.loads(line)
        for line in GATE_EVAL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    known = {r["name"].lower() for r in rows if r["type"] == "entity"}
    turns = [r for r in rows if r["type"] == "turn"]
    cfg = Config.load(env={})
    wake = WakePhrases(cfg.wake_phrases)

    def known_entity(text: str) -> bool:
        return any(re.search(rf"\b{re.escape(n)}\b", text.lower()) for n in known)

    misses, false_extracts = [], []
    for r in turns:
        d = gate(
            wake.normalize(r["text"]),
            patterns=compile_patterns(cfg.gate_patterns),
            min_words=cfg.gate_min_words,
            known_entity=known_entity,
            ignore_names=wake.words,
        )
        if r["extract"] and not d.extract:
            misses.append((r["text"], d.reason))
        if not r["extract"] and d.extract:
            false_extracts.append((r["text"], d.reason))
    assert len(turns) >= 40
    assert misses == [], f"personal turns dropped: {misses}"
    assert len(false_extracts) <= 1, f"wasted LLM calls: {false_extracts}"


def test_extractor_strips_wake_phrase_before_gate_and_llm(tmp_path: Path) -> None:
    llm = FakeLLM(
        responses={"brother": {"facts": [{"text": "The user's brother lives in Denver."}]}}
    )
    with make_engine(tmp_path, llm) as e:
        uid = e.observe_turn("Hey Jarvis, my brother just moved to Denver", "Nice!", "s1")
        assert e.flush(5)
        assert episode_state(e, uid) == 1
        assert llm.calls and "Hey Jarvis" not in llm.calls[0].user
        assert "USER TURN:\nmy brother just moved to Denver" in llm.calls[0].user


# ---------------------------------------------------------------- rate cap + idempotency (D-034)
def test_hourly_cap_defers_and_drains(tmp_path: Path) -> None:
    llm = FakeLLM(default={"facts": [{"text": "The user likes something."}]})
    now = [1000.0]
    with make_engine(tmp_path, llm, max_extractions_per_hour=2) as e:
        assert e.extractor is not None
        e.extractor.limiter.clock = lambda: now[0]
        ids = [e.observe_turn(f"I really like hobby number {i}", "ok", "s") for i in range(4)]
        assert e.flush(5)
        assert [episode_state(e, i) for i in ids] == [1, 1, 0, 0]  # two deferred, still pending
        assert len(llm.calls_for("ExtractionResponse")) == 2
        now[0] += 3601  # an hour later: 2 more calls; the new turn takes one, the backlog one
        new1 = e.observe_turn("I also like hiking a lot", "ok", "s")
        assert e.flush(5)
        assert [episode_state(e, i) for i in [*ids, new1]] == [1, 1, 1, 0, 1]
        assert len(llm.calls_for("ExtractionResponse")) == 4  # never more than 2 per hour
        now[0] += 3601  # and the rest drains in the next window
        new2 = e.observe_turn("I also like baking bread", "ok", "s")
        assert e.flush(5)
        assert all(episode_state(e, i) == 1 for i in [*ids, new1, new2])
        assert len(llm.calls_for("ExtractionResponse")) == 6


def test_processing_is_idempotent(tmp_path: Path) -> None:
    llm = FakeLLM(responses={"Denver": {"facts": [{"text": "The user lives in Denver."}]}})
    with make_engine(tmp_path, llm) as e:
        uid = e.observe_turn("I moved to Denver last month", "ok", "s")
        assert e.flush(5)
        assert e.process_episode(uid).status == "already"
        assert len(llm.calls_for("ExtractionResponse")) == 1


def test_failed_batch_leaves_no_junk_entities(tmp_path: Path) -> None:
    """v0.2 review: subjects are created only when a fact is written."""
    from hearthmem.errors import LLMError

    def responder(system: str, user: str, schema: str) -> Any:
        if schema == "ExtractionResponse":
            return {
                "facts": [
                    {"text": "The user likes tea a lot."},
                    {"text": "Zed is a cat.", "subject": "Zed", "subject_type": "pet"},
                ]
            }
        raise LLMError("decision call failed")

    with make_engine(tmp_path, FakeLLM(responder=responder)) as e:
        e.remember("The user likes tea.", decide=False)  # makes the decision call happen
        uid = e.observe_turn("I like tea a lot, and my cat Zed is great", "ok", "s")
        assert e.flush(5)
        assert episode_state(e, uid) == 0  # left pending for a retry
        assert e.resolve_entity("Zed") is None  # ...and no entity was created for it
