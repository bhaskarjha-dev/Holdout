"""Pure-Python normalisers for RBI/SEBI circular references, Indian dates, and INR amounts."""

from __future__ import annotations

import difflib
import re
import unicodedata
from datetime import date

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_CIRCULAR_RE = re.compile(
    r"\b(?:RBI|SEBI|DBOD|DOR|DNBS|FIDD|FEMA|CO|CIR|MASTER\s+DIRECTION)"
    r"(?:\s*[./-]\s*[A-Z0-9]+){2,10}\b",
    re.IGNORECASE,
)

_INR_AMOUNT_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(crores?|cr\.?|lakhs?|lacs?|millions?|m|billions?|bn|thousands?|k)?\b"
    r"|\b([0-9][0-9,]*(?:\.[0-9]+)?)\s*(crores?|lakhs?|lacs?)\b",
    re.IGNORECASE,
)

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DMY_NUM_RE = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")
_DMY_TEXT_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+),?\s+(\d{4})\b",
    re.IGNORECASE,
)
_MDY_TEXT_RE = re.compile(
    r"\b([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
    re.IGNORECASE,
)

_MULTIPLIER_MAP: dict[str, float] = {
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "cr": 10_000_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "lac": 100_000.0,
    "lacs": 100_000.0,
    "million": 1_000_000.0,
    "millions": 1_000_000.0,
    "m": 1_000_000.0,
    "billion": 1_000_000_000.0,
    "billions": 1_000_000_000.0,
    "bn": 1_000_000_000.0,
    "thousand": 1_000.0,
    "thousands": 1_000.0,
    "k": 1_000.0,
}


def _clean_unicode(text: str) -> str:
    """Normalize Unicode with NFKC and strip invisible formatting artifacts."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = (
        normalized.replace("\u200b", "")
        .replace("\ufeff", "")
        .replace("\u00a0", " ")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    return re.sub(r"\s+", " ", normalized).strip()


def normalize_circular_ref(ref: str) -> str:
    """Canonicalise an RBI or SEBI circular identifier string."""
    cleaned = _clean_unicode(ref).upper()
    cleaned = re.sub(r"\s*/\s*", "/", cleaned)
    cleaned = re.sub(r"\s*\.\s*", ".", cleaned)
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    return cleaned.strip(" .,;:")


def extract_circular_ids(text: str) -> list[str]:
    """Extract and canonicalise RBI/SEBI circular identifiers appearing in text."""
    cleaned = _clean_unicode(text)
    seen: list[str] = []
    for match in _CIRCULAR_RE.finditer(cleaned):
        cand = normalize_circular_ref(match.group(0))
        if "/" in cand and cand not in seen:
            seen.append(cand)
    return seen


def parse_indian_date(text: str) -> date | None:
    """Parse common Indian regulatory date formats into a datetime.date."""
    cleaned = _clean_unicode(text)

    if match := _ISO_DATE_RE.search(cleaned):
        y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
        try:
            return date(y, m, d)
        except ValueError:
            pass

    if match := _DMY_TEXT_RE.search(cleaned):
        d_str, mon_str, y_str = match.group(1), match.group(2).lower(), match.group(3)
        if mon_str in _MONTH_MAP:
            try:
                return date(int(y_str), _MONTH_MAP[mon_str], int(d_str))
            except ValueError:
                pass

    if match := _MDY_TEXT_RE.search(cleaned):
        mon_str, d_str, y_str = match.group(1).lower(), match.group(2), match.group(3)
        if mon_str in _MONTH_MAP:
            try:
                return date(int(y_str), _MONTH_MAP[mon_str], int(d_str))
            except ValueError:
                pass

    if match := _DMY_NUM_RE.search(cleaned):
        d, m, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
        try:
            return date(y, m, d)
        except ValueError:
            try:
                return date(y, d, m)
            except ValueError:
                return None

    return None


def parse_inr_amount(text: str) -> float | None:
    """Parse Indian Rupee strings (including lakh/crore suffixes) into numeric INR."""
    cleaned = _clean_unicode(text)
    match = _INR_AMOUNT_RE.search(cleaned)
    if match is None:
        return None
    num_raw = match.group(1) or match.group(3)
    unit_raw = match.group(2) or match.group(4) or ""
    if not num_raw:
        return None
    base = float(num_raw.replace(",", ""))
    unit_key = unit_raw.lower().strip(".")
    multiplier = _MULTIPLIER_MAP.get(unit_key, 1.0)
    return base * multiplier


def _replace_inr_matches(text: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        num_raw = match.group(1) or match.group(3)
        unit_raw = match.group(2) or match.group(4) or ""
        if not num_raw:
            return match.group(0)
        base = float(num_raw.replace(",", ""))
        mult = _MULTIPLIER_MAP.get(unit_raw.lower().strip("."), 1.0)
        val = base * mult
        if val.is_integer():
            return f"inr {int(val)}"
        return f"inr {val:.2f}"

    return _INR_AMOUNT_RE.sub(_sub, text)


def _replace_dates(text: str) -> str:
    def _sub_dmy_text(match: re.Match[str]) -> str:
        parsed = parse_indian_date(match.group(0))
        return parsed.isoformat() if parsed else match.group(0)

    out = _DMY_TEXT_RE.sub(_sub_dmy_text, text)
    out = _MDY_TEXT_RE.sub(_sub_dmy_text, out)
    out = _DMY_NUM_RE.sub(_sub_dmy_text, out)
    return out


def _normalize_regulatory_once(text: str) -> str:
    cleaned = _clean_unicode(text)
    cleaned = _replace_dates(cleaned)
    cleaned = _replace_inr_matches(cleaned)
    cleaned = _CIRCULAR_RE.sub(lambda m: normalize_circular_ref(m.group(0)), cleaned)
    cleaned = cleaned.lower()
    cleaned = re.sub(r"[^\w\s/%.-]", " ", cleaned)
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|(?:percent|per cent)\b)", r"\1%", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned


def normalize_regulatory_text(text: str) -> str:
    """Normalize text for Indian regulatory comparison (identifiers, dates, INR, whitespace)."""
    current = text
    for _ in range(4):
        updated = _normalize_regulatory_once(current)
        if updated == current:
            return updated
        current = updated
    return current


def fuzzy_similarity(prediction: str, target: str) -> float:
    """Normalized difflib SequenceMatcher similarity in [0.0, 1.0]."""
    norm_pred = normalize_regulatory_text(prediction)
    norm_target = normalize_regulatory_text(target)
    if not norm_pred and not norm_target:
        return 1.0
    if not norm_pred or not norm_target:
        return 0.0
    return difflib.SequenceMatcher(None, norm_pred, norm_target).ratio()


def regulatory_match(
    prediction: str,
    target: str,
    *,
    numeric_rel_tol: float = 1e-4,
) -> bool:
    """Return True if prediction matches target under domain-normalized rules."""
    if normalize_regulatory_text(prediction) == normalize_regulatory_text(target):
        return True

    pred_amt = parse_inr_amount(prediction)
    tgt_amt = parse_inr_amount(target)
    if pred_amt is not None and tgt_amt is not None:
        if tgt_amt == 0:
            return pred_amt == 0
        # Ensure unit-only numeric match doesn't falsely pass long dissimilar prose
        if (
            abs(pred_amt - tgt_amt) / abs(tgt_amt) <= numeric_rel_tol
            and len(prediction.split()) <= 12
            and len(target.split()) <= 12
        ):
            return True

    pred_date = parse_indian_date(prediction)
    tgt_date = parse_indian_date(target)
    if (
        pred_date is not None
        and tgt_date is not None
        and pred_date == tgt_date
        and len(prediction.split()) <= 8
        and len(target.split()) <= 8
    ):
        return True

    pred_cids = extract_circular_ids(prediction)
    tgt_cids = extract_circular_ids(target)
    return bool(
        pred_cids
        and tgt_cids
        and pred_cids == tgt_cids
        and len(prediction.split()) <= 8
        and len(target.split()) <= 8
    )
