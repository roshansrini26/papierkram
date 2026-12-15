"""Redaction tests on a made-up letter: what must disappear, and what must survive."""

from papierkram.letters.redact import redact

LETTER = """ARD ZDF Deutschlandradio Beitragsservice, 50656 Köln
Max Mustermann
Musterstraße 12a
21073 Hamburg

Beitragsnummer: 123 456 789
Aktenzeichen: 1234567890

Sehr geehrter Herr Mustermann,
wir haben am 02.12.2026 von Ihrem Konto DE89 3704 0044 0532 0130 00 den Betrag von 55,08 Euro abgebucht.
Bitte zahlen Sie den nächsten Betrag bis zum 15.01.2027.
Fragen? Schreiben Sie an max.mustermann@example.org. Versichertennummer: A123456789
"""


def test_personal_data_with_a_fixed_shape_is_masked():
    text = redact(LETTER).text
    for personal in [
        "DE89 3704",
        "A123456789",
        "max.mustermann@example.org",
        "Musterstraße 12a",
        "21073 Hamburg",
    ]:
        assert personal not in text


def test_what_the_reply_needs_is_kept():
    text = redact(LETTER).text
    for needed in ["123 456 789", "1234567890", "55,08 Euro", "15.01.2027", "02.12.2026", "Beitragsservice"]:
        assert needed in text


def test_placeholders_show_what_was_there():
    text = redact(LETTER).text
    assert "von Ihrem Konto [IBAN] den Betrag" in text
    assert "[EMAIL]" in text


def test_iban_without_spaces_is_masked():
    assert redact("IBAN DE89370400440532013000 bitte").text == "IBAN [IBAN] bitte"


def test_counts_say_what_was_masked_without_the_values():
    counts = redact(LETTER).counts
    assert counts["IBAN"] == 1
    assert counts["PLZ_ORT"] == 2  # your postcode and the sender's
    assert "123 456 789" not in str(counts)


def test_an_amount_is_not_mistaken_for_a_postcode():
    assert redact("Offener Betrag: 12500 Euro").text == "Offener Betrag: 12500 Euro"


def test_shortened_iban_is_masked_but_the_bic_is_kept():
    text = redact("Konto DE1234****23 BIC COBADEFFXXX").text
    assert text == "Konto [IBAN] BIC COBADEFFXXX"


def test_shortened_iban_with_spaces_is_masked():
    assert redact("IBAN DE12 3456 **** **** **12 34 wurde belastet").text == "IBAN [IBAN] wurde belastet"


def test_names_in_the_address_block_and_salutation_are_masked():
    text = redact(LETTER).text
    assert "Max Mustermann" not in text
    assert "Sehr geehrter Herr [NAME]," in text
    assert redact("Sehr geehrte Frau Dr. Müller,").text == "Sehr geehrte Frau [NAME],"


def test_names_elsewhere_are_not_caught_yet():
    """A known gap, written down as a test: a name in running text needs the Week 5 named-entity model."""
    assert "Max Mustermann" in redact("Kontoinhaber: Max Mustermann").text
