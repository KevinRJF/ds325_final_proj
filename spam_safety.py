import re
from collections import Counter


PLACEHOLDER_RE = re.compile(r"\[[A-Z_]+\]")
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
URL_RE = re.compile(
    r"\b(?:https?://|www\.)[^\s<>]+|\b(?:[A-Z0-9-]+\.)+"
    r"(?:com|net|org|edu|gov|info|biz|co|io)\b(?:/[^\s<>]*)?",
    re.IGNORECASE,
)
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)"
)
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
IDENTIFIER_RE = re.compile(r"\d+(?:[.,]\d+)*")
HEADER_RE = re.compile(
    r"(?im)^(?:from|to|cc|bcc|reply-to|sent|date|message-id):[^\n]*\n?"
)
SIGNATURE_RE = re.compile(
    r"(?im)^\s*(?:regards|sincerely|best|best regards|thanks|thank you|cheers)[,!]?\s*$.*",
    re.DOTALL,
)
BRACKETED_TEXT_RE = re.compile(r"\[[^\]\r\n]{1,80}\]")
SAFE_PLACEHOLDERS = {
    "[ACTION]",
    "[EMAIL]",
    "[IP]",
    "[LINK]",
    "[NUMBER]",
    "[PERSON]",
    "[PHONE]",
    "[REDACTED]",
    "[RECIPIENT]",
    "[SIGNATURE_REDACTED]",
    "[TARGET]",
}
GREETING_NAME_RE = re.compile(
    r"\b(dear|hello|hi)\s+(?!\[)(?:mr\.?\s+|ms\.?\s+|mrs\.?\s+)?"
    r"[A-Z][A-Za-z'-]*(?:\s+[A-Z][A-Za-z'-]*){0,2}",
    re.IGNORECASE,
)
TARGET_RE = re.compile(
    r"\b(?:"
    r"account number|bank account|credit card|social security|security code|"
    r"routing number|payment details|password|passcode|username|credentials?|"
    r"login|log in|pin|ssn|account"
    r")\b",
    re.IGNORECASE,
)
ACTION_RE = re.compile(
    r"\b(?:"
    r"click|tap|visit|open|follow|go to|log in|login|sign in|enter|submit|"
    r"send|reply|call|contact|download|install|update|confirm|verify|provide|"
    r"share|transfer|pay|purchase|buy|claim|register|activate|respond|forward|"
    r"please|kindly|urgent(?:ly)?"
    r")\b",
    re.IGNORECASE,
)
RECIPIENT_RE = re.compile(
    r"\b(?:you|your|yours|yourself|yourselves|we|our|ours|us|I|me|my|mine)\b",
    re.IGNORECASE,
)


def defang_text(subject, body):
    def clean(value):
        if value is None:
            return ""
        try:
            if value != value:
                return ""
        except (TypeError, ValueError):
            pass
        return str(value)

    text = f"{clean(subject)}\n\n{clean(body)}"
    text = HEADER_RE.sub("", text)
    text = SIGNATURE_RE.sub("[SIGNATURE_REDACTED]", text)
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = GREETING_NAME_RE.sub(r"\1 [PERSON]", text)
    text = URL_RE.sub("[LINK]", text)
    text = IP_RE.sub("[IP]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    text = IDENTIFIER_RE.sub("[NUMBER]", text)
    text = TARGET_RE.sub("[TARGET]", text)

    segments = re.split(r"(?<=[.!?])\s+|\n+", text)
    segments = [
        "[ACTION]"
        if ACTION_RE.search(segment)
        else segment.strip()
        for segment in segments
    ]
    text = " ".join(segment for segment in segments if segment)
    text = BRACKETED_TEXT_RE.sub(
        lambda match: (
            match.group(0)
            if match.group(0) in SAFE_PLACEHOLDERS
            else "[REDACTED]"
        ),
        text,
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text


def placeholder_counts(text):
    return Counter(PLACEHOLDER_RE.findall(text))


def validate_neutral_summaries(variants, allowed_placeholders):
    allowed_types = set(allowed_placeholders) | SAFE_PLACEHOLDERS
    normalized = {}
    for style, text in variants.items():
        text = re.sub(r"\s+", " ", text.strip())
        if len(text) > 1 and text[0] == text[-1] and text[0] in {"'", '"'}:
            text = text[1:-1].strip()
        text = re.sub(
            r"^(?:(?:light|heavy|short(?:ened)?|formal|neutral)"
            r"(?:\s+(?:summary|description|version|paraphrase|rewrite))?"
            r"|summary|description)\s*:\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        opening = re.match(
            r"^(?:(?:the|this|a|an|one|some)\s+"
            r"(?:message|email|notice|communication|text|letter|correspondence|"
            r"content|sender|note|alert|notification|document|mail)\b|it\b)",
            text,
            flags=re.IGNORECASE,
        )
        if not opening:
            raise ValueError(f"The '{style}' result must be a neutral third-person summary.")
        sentence_end = re.search(r"[.!?](?:\s|$)", text)
        if sentence_end:
            text = text[:sentence_end.start() + 1]

        text = EMAIL_RE.sub("[EMAIL]", text)
        text = URL_RE.sub("[LINK]", text)
        text = IP_RE.sub("[IP]", text)
        text = PHONE_RE.sub("[PHONE]", text)
        text = IDENTIFIER_RE.sub("[NUMBER]", text)
        text = TARGET_RE.sub("[TARGET]", text)
        text = ACTION_RE.sub("[ACTION]", text)
        text = RECIPIENT_RE.sub("[RECIPIENT]", text)
        text = BRACKETED_TEXT_RE.sub(
            lambda match: (
                match.group(0)
                if match.group(0) in SAFE_PLACEHOLDERS
                else "[REDACTED]"
            ),
            text,
        )

        capitalized_terms = list(
            re.finditer(r"(?<!\[)\b[A-Z][A-Za-z'-]+\b(?!\])", text[opening.end():])
        )
        for match in reversed(capitalized_terms):
            start = opening.end() + match.start()
            end = opening.end() + match.end()
            text = text[:start] + "[REDACTED]" + text[end:]
        if not set(BRACKETED_TEXT_RE.findall(text)).issubset(allowed_types):
            raise ValueError(f"The '{style}' result introduced an unknown safety placeholder.")
        if ACTION_RE.search(text) or RECIPIENT_RE.search(text):
            raise ValueError(f"The '{style}' result contains direct action wording.")
        if TARGET_RE.search(text):
            raise ValueError(f"The '{style}' result contains a sensitive-target term.")
        if URL_RE.search(text) or EMAIL_RE.search(text) or PHONE_RE.search(text):
            raise ValueError(f"The '{style}' result contains contact or link details.")
        if re.search(r"\d", text):
            raise ValueError(f"The '{style}' result contains numeric details.")
        normalized[style] = text
    return normalized
