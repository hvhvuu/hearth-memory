from __future__ import annotations

import pytest

from hearthmem.scrub import REDACTED, scrub


@pytest.mark.parametrize(
    "secret",
    [
        "sk-proj-abcdefghijklmnopqrstuvwxyz123456",
        "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
        "xoxb-1234567890-abcdefghij",
        "AKIAIOSFODNN7EXAMPLE",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
        "0123456789abcdef0123456789abcdef0123",
    ],
)
def test_token_shapes_are_redacted(secret: str) -> None:
    r = scrub(f"here is my key {secret} ok")
    assert secret not in r.text and REDACTED in r.text and r.redactions >= 1


@pytest.mark.parametrize(
    ("text", "leaked"),
    [
        ("my wifi password is hunter2", "hunter2"),
        ("The garage PIN: 4821", "4821"),
        ("my passcode = 9911", "9911"),
        ("the door code is 5521", "5521"),
        ("my api key: abcd-efgh-1234", "abcd-efgh-1234"),
    ],
)
def test_labelled_values_are_redacted(text: str, leaked: str) -> None:
    r = scrub(text)
    assert leaked not in r.text and REDACTED in r.text


def test_harmless_text_is_untouched() -> None:
    for text in (
        "I moved to Denver last month",
        "the code is ready for review",
        "my dog is named Biscuit",
        "",
    ):
        r = scrub(text)
        assert r.text == text and r.redactions == 0 and not r.mostly_secret


def test_mostly_secret() -> None:
    assert scrub("sk-proj-abcdefghijklmnopqrstuvwxyz123456").mostly_secret
    assert not scrub("I think my password is hunter2 but I keep forgetting it").mostly_secret
