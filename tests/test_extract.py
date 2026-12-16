"""Extraction tests. The model is a fake that returns what we tell it to, including invented facts,
so these tests check OUR code: the check against the letter and the conversion. How often the real
model finds the right fact is a question for the Week 3 evals, not for a unit test."""

from datetime import date
from decimal import Decimal

import pytest

from papierkram.letters.extract import (
    ModelAnswer,
    extract_fields,
    find_references,
    is_in_letter,
    parse_amount,
    parse_date,
)
from papierkram.letters.redact import redact

LETTER = """ARD ZDF Deutschlandradio
Beitragsservice, 50656 Köln
Max Mustermann
Musterstraße 12a
21073 Hamburg

Beitragsnummer: 123 456 789
Köln, 02.12.2026

Sehr geehrter Herr Mustermann,
bitte zahlen Sie den offenen Betrag von 1.255,08 Euro bis zum 15.01.2027.
Gegen diesen Bescheid können Sie innerhalb eines Monats Widerspruch einlegen.
"""


class FakeExtractor:
    """Stands in for the chat model: hands back a prepared ModelAnswer and records the prompt."""

    def __init__(self, **facts):
        defaults = {
            "letter_type": "payment_request",
            "sender": None,
            "action_deadline": None,
            "objection_period": None,
            "amount": None,
        }
        self.answer = ModelAnswer(**(defaults | facts))
        self.last_prompt = ""

    def with_structured_output(self, schema):
        assert schema is ModelAnswer
        return self

    def invoke(self, prompt: str) -> ModelAnswer:
        self.last_prompt = prompt
        return self.answer


def extract(**facts):
    return extract_fields(redact(LETTER), FakeExtractor(**facts))


def test_facts_in_the_letter_are_kept_and_converted():
    fields = extract(
        sender="ARD ZDF Deutschlandradio Beitragsservice",  # broken over two lines in the letter
        action_deadline="15.01.2027",
        amount="1.255,08 Euro",
    )
    assert fields.sender == "ARD ZDF Deutschlandradio Beitragsservice"
    assert fields.action_deadline == date(2027, 1, 15)
    assert fields.amount == Decimal("1255.08")
    assert fields.references == {"Beitragsnummer": "123 456 789"}
    assert fields.not_found == []


def test_an_invented_deadline_is_dropped_and_reported():
    fields = extract(action_deadline="31.01.2027")
    assert fields.action_deadline is None
    assert fields.action_deadline_text is None
    assert fields.not_found == ["action_deadline"]


def test_a_missing_fact_is_not_reported_as_invented():
    assert extract(amount=None, sender="").not_found == []


def test_both_deadlines_are_kept_side_by_side():
    """With one field, llama3.1:8b returned the payment date in only 5 of 15 runs on a letter like this."""
    fields = extract(action_deadline="15.01.2027", objection_period="innerhalb eines Monats")
    assert fields.action_deadline == date(2027, 1, 15)
    assert fields.objection_period == "innerhalb eines Monats"


def test_an_invented_objection_period_is_dropped_and_reported():
    fields = extract(objection_period="innerhalb von zwei Wochen")
    assert fields.objection_period is None
    assert fields.not_found == ["objection_period"]


def test_an_action_deadline_without_a_date_is_kept_as_text():
    fields = extract(action_deadline="innerhalb eines Monats")
    assert fields.action_deadline is None
    assert fields.action_deadline_text == "innerhalb eines Monats"


def test_a_real_but_wrong_date_is_not_caught():
    """A known gap, written down as a test: the letter's own date passes the check. The user confirms."""
    assert extract(action_deadline="02.12.2026").action_deadline == date(2026, 12, 2)


def test_the_model_only_sees_the_redacted_letter():
    llm = FakeExtractor()
    extract_fields(redact(LETTER), llm)
    assert "Mustermann" not in llm.last_prompt
    assert "Musterstraße" not in llm.last_prompt
    assert "15.01.2027" in llm.last_prompt


def test_a_comma_in_place_of_a_line_break_is_accepted():
    """Seen with llama3.1:8b, which joins the two lines of the sender with a comma."""
    fields = extract(sender="ARD ZDF Deutschlandradio, Beitragsservice")
    assert fields.sender == "ARD ZDF Deutschlandradio, Beitragsservice"
    assert fields.not_found == []


def test_a_comma_inside_a_number_still_counts():
    assert not is_in_letter("1.255 08", LETTER)


@pytest.mark.parametrize("part", ["5.01.2027", "15.01", "255,08", "1.255", "Beitrag"])
def test_part_of_a_longer_number_or_word_does_not_count(part):
    assert not is_in_letter(part, LETTER)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("15.01.2027", date(2027, 1, 15)),
        ("bis zum 1. März 2027", date(2027, 3, 1)),
        ("15.01.", None),  # no year: do not guess one
        ("31.02.2027", None),
        ("01.01.2027 bis 31.03.2027", None),  # two dates: which one?
    ],
)
def test_parse_date(text, expected):
    assert parse_date(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("55,08 Euro", Decimal("55.08")),
        ("1.234,56 €", Decimal("1234.56")),
        ("EUR 250", Decimal("250.00")),
        ("55.08 Euro", None),  # probably a misread comma: ask instead of guessing
        ("keine Angabe", None),
    ],
)
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Beitragsnummer 123 456 789 vom Konto", {"Beitragsnummer": "123 456 789"}),
        ("Aktenzeichen: HH/2026-1234 02.12.2026", {"Aktenzeichen": "HH/2026-1234"}),
        ("Kundennummer\n4711", {"Kundennummer": "4711"}),
        ("Aktenzeichen: 02.12.2026", {}),
        ("Bitte geben Sie Ihre Beitragsnummer an.", {}),
    ],
)
def test_find_references(text, expected):
    assert find_references(text) == expected
