"""Mask personal data in a letter's text before anything else sees it.

This is the regex layer: it catches personal data that has a fixed shape (IBAN, health insurance
number, e-mail, street address, postcode and city) and names in the two places where letters
reliably put them (the address block and the salutation). A name anywhere else needs a
named-entity model, which comes with the Week 5 guardrails.

What is deliberately KEPT, because the reply needs it: dates, amounts, the Beitragsnummer
and the letter's reference number (Aktenzeichen).
"""

import re
from dataclasses import dataclass

NAME = r"[A-ZÄÖÜ][a-zäöüß]+(?:[ -][A-ZÄÖÜ][a-zäöüß]+){0,2}"

# Applied in this order: IBANs first, because their digits could otherwise be eaten by other
# patterns, and the street before the name, because the name rule looks for the [STRASSE] line.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # DE89 3704 0044 0532 0130 00, with or without spaces
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b")),
    # An IBAN the sender already shortened, such as DE1234****23: the rest still points to your account.
    # Each group must hold a digit or a *, so a following "BIC" is not swallowed.
    (
        "IBAN",
        re.compile(r"\b(?=[A-Z]{2}\d{2}[A-Z0-9 ]*\*)[A-Z]{2}\d{2}(?:\s?(?=[A-Z0-9*]*[\d*])[A-Z0-9*]{1,4})+"),
    ),
    # Krankenversichertennummer: one capital letter and 9 digits, e.g. A123456789
    ("VERSICHERTENNUMMER", re.compile(r"\b[A-Z]\d{9}\b")),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    # Musterstraße 12a. Only streets ending in a common street word: "Am Hang 3" is missed.
    (
        "STRASSE",
        re.compile(
            r"\b[A-ZÄÖÜ][\wäöüß-]*(?:straße|strasse|str\.|weg|allee|platz|ring|gasse|damm|chaussee)"
            r"\s+\d+\s?[a-zA-Z]?\b"
        ),
    ),
    # 21073 Hamburg, but not an amount like "12500 Euro"
    ("PLZ_ORT", re.compile(r"\b\d{5}\s+(?!Euro\b|EUR\b)[A-ZÄÖÜ][a-zäöüß]+(?:[ -][A-ZÄÖÜ][a-zäöüß]+)*")),
    # The address block: the line right above the street is the recipient's name.
    ("NAME", re.compile(rf"^{NAME}$(?=\n\[STRASSE\])", re.MULTILINE)),
    # The salutation: "Sehr geehrter Herr Mustermann", "Frau Dr. Müller"
    ("NAME", re.compile(rf"(?:(?<=\bHerr )|(?<=\bHerrn )|(?<=\bFrau ))(?:Dr\. )?{NAME}")),
]


@dataclass(frozen=True)
class Redacted:
    text: str
    counts: dict[str, int]  # how many of each kind were masked: safe to log, unlike the values


def redact(text: str) -> Redacted:
    """Replace every match with a placeholder such as [IBAN], so the model knows something was there."""
    counts: dict[str, int] = {}
    for label, pattern in PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            counts[label] = counts.get(label, 0) + n
    return Redacted(text=text, counts=counts)
