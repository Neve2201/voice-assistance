"""Entity extraction for customer support queries (order IDs, emails, dates, amounts)."""

import re
from typing import Dict, List

ORDER_ID_PATTERN = re.compile(r"\b(?:ORD|ORDER|#)?[-_ ]?([A-Z0-9]{5,12})\b", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\d{10}\b")


def extract_entities(text: str) -> Dict[str, List[str]]:
    """Extract structured entities from customer text."""
    if not text:
        return {"order_ids": [], "emails": [], "phones": []}

    emails = EMAIL_PATTERN.findall(text)
    phones = PHONE_PATTERN.findall(text)
    # Only match order IDs that contain at least one digit
    raw_orders = ORDER_ID_PATTERN.findall(text)
    order_ids = [o for o in raw_orders if any(c.isdigit() for c in o) and o not in phones]

    return {
        "order_ids": list(dict.fromkeys(order_ids)),
        "emails": list(dict.fromkeys(emails)),
        "phones": list(dict.fromkeys(phones)),
    }
