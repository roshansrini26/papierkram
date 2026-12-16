"""Pull the key facts out of a redacted letter: type, sender, deadline, amount, reference numbers.

The work is split by what each side is good at:
- the model FINDS: it reads the letter and copies out the words that state a fact
- plain code CHECKS and CONVERTS: are those words really in the letter, and which date or sum are they?

So an invented deadline is dropped. What this cannot catch: a real date that is the wrong one
(the letter's own date instead of the deadline), or an OCR misread. That is why the user confirms.
"""

import re
from datetime import date
from decimal import Decimal
from typing import Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from papierkram.letters.redact import Redacted
from papierkram.prompts import EXTRACT_PROMPT

LetterType = Literal["payment_request", "reminder", "decision", "document_request", "information", "other"]

MONTHS = "januar februar märz april mai juni juli august september oktober november dezember".split()

# 15.01.2027 or 15. Januar 2027
DATE = re.compile(rf"\b(\d{{1,2}})\.\s?(?:(\d{{1,2}})\.|({'|'.join(MONTHS)}))\s?(\d{{4}})\b", re.IGNORECASE)

# 55,08 Euro or 1.234,56 € or 250 EUR. In German the dot groups thousands and the comma marks cents,
# so "55.08" does not match: it is probably a misread comma, and guessing is worse than asking.
AMOUNT = re.compile(
    r"(?:(?:EUR|€)\s?)?(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{2}))?(?:\s?(?:Euro|EUR|€))?", re.IGNORECASE
)

# "Beitragsnummer: 123 456 789" or "Aktenzeichen HH/2026-1234", also with the number on the next line.
# Later groups must start with a digit, so the match stops at the next word. A date is never a reference.
NOT_A_DATE = r"(?!\d{1,2}\.\d{1,2}\.)"
REFERENCE = re.compile(
    r"\b(Beitragsnummer|Aktenzeichen|Geschäftszeichen|Kassenzeichen|Kundennummer|Vertragsnummer|Rechnungsnummer)"
    rf"\s*:?\s*{NOT_A_DATE}"
    rf"((?:[A-Z]{{1,4}}[ /-]?)?\d[\dA-Z]*(?:[ /.-]{NOT_A_DATE}\d[\dA-Z]*)*)"
)


class ModelAnswer(BaseModel):
    """What the model fills in. Facts are strings copied from the letter, never converted by the model."""

    letter_type: LetterType
    sender: str | None
    action_deadline: str | None
    objection_period: str | None
    amount: str | None


class LetterFields(BaseModel):
    """What the rest of the app uses. Every fact here was found word for word in the letter."""

    letter_type: LetterType  # the model's judgement: there is no wording to check it against
    sender: str | None = None
    action_deadline: date | None = None  # pay, reply or send something by this date
    action_deadline_text: str | None = None  # kept even if it is not a date: "innerhalb von 14 Tagen"
    objection_period: str | None = None  # words only: the end date depends on when the letter arrived
    amount: Decimal | None = None
    amount_text: str | None = None
    references: dict[str, str] = Field(default_factory=dict)  # {"Beitragsnummer": "123 456 789"}
    not_found: list[str] = Field(default_factory=list)  # facts the model gave that are not in the letter


def normalise(text: str) -> str:
    """Ignore line breaks, repeated spaces, case and commas between words: the model changes those.

    It writes a comma where the letter has a line break. A comma before a digit stays: 55,08 is a number.
    """
    text = re.sub(r",(?!\d)", " ", text)
    return " ".join(text.split()).casefold()


def is_in_letter(value: str, letter: str) -> bool:
    """True if the letter contains the value as a whole, not as part of a longer number or word.

    Without the edges, "5.01.2027" would be found inside "15.01.2027" and "255,08" inside "1.255,08".
    """
    pattern = rf"(?<!\w)(?<!\d[.,]){re.escape(normalise(value))}(?!\w)(?![.,]\d)"
    return re.search(pattern, normalise(letter)) is not None


def parse_date(text: str) -> date | None:
    """Return the date in the text, or None if there is no complete date or more than one."""
    matches = DATE.findall(text)
    if len(matches) != 1:
        return None
    day, month, month_name, year = matches[0]
    month_number = int(month) if month else MONTHS.index(month_name.lower()) + 1
    try:
        return date(int(year), month_number, int(day))
    except ValueError:  # 31.02.2027: a misread, not a date
        return None


def parse_amount(text: str) -> Decimal | None:
    """Return a German amount as a Decimal, or None if the text is anything else."""
    match = AMOUNT.fullmatch(text.strip())
    if match is None:
        return None
    euros, cents = match.groups()
    return Decimal(f"{euros.replace('.', '')}.{cents or '00'}")


def find_references(text: str) -> dict[str, str]:
    """Reference numbers have a label and a fixed shape, so a regex is enough and cannot invent one."""
    references: dict[str, str] = {}
    for label, number in REFERENCE.findall(text):
        references.setdefault(label, number)  # the first one is in the letterhead
    return references


def extract_fields(letter: Redacted, llm: BaseChatModel) -> LetterFields:
    """Ask the model for the facts, then keep only those that are really in the letter.

    Takes a `Redacted`, not a string, so a letter cannot reach the model without passing redact() first.
    """
    answer = llm.with_structured_output(ModelAnswer).invoke(EXTRACT_PROMPT.format(letter=letter.text))

    found: dict[str, str] = {}
    not_found: list[str] = []
    for name in ("sender", "action_deadline", "objection_period", "amount"):
        value = (getattr(answer, name) or "").strip()
        if not value:
            continue
        if is_in_letter(value, letter.text):
            found[name] = value
        else:
            not_found.append(name)

    return LetterFields(
        letter_type=answer.letter_type,
        sender=found.get("sender"),
        action_deadline=parse_date(found.get("action_deadline", "")),
        action_deadline_text=found.get("action_deadline"),
        objection_period=found.get("objection_period"),
        amount=parse_amount(found.get("amount", "")),
        amount_text=found.get("amount"),
        references=find_references(letter.text),
        not_found=not_found,
    )
