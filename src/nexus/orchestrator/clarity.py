"""Clarity rule: a question must name a product, or we ask which one.

A product is any mortgage or auto loan term below (a mortgage type such as conforming, jumbo,
FHA, HELOC; "mortgage" itself; new or used auto, vehicle, car). Questions that name a policy
document (HL-204) or a cross-product topic (fair lending, hardship, adverse action) are clear
without one. Questions are judged alone: a bare answer like "conforming" to a follow-up is not
combined with the earlier question until session memory exists.
"""

import re
from collections.abc import Sequence

FOLLOW_UP = "Which product: conforming, jumbo, FHA, HELOC, new auto or used auto?"

_PRODUCT = re.compile(
    r"\b(?:mortgages?|conforming|jumbo|fha|va|usda|heloc|home\s+equity|home\s+loans?|"
    r"refinanc\w*|residence|auto|autos|vehicles?|cars?)\b",
    re.IGNORECASE,
)
_DOC_ID = re.compile(r"\b(?:HL|AL|CM)-\d{3}\b", re.IGNORECASE)


def follow_up_for(question: str, cross_product_topics: Sequence[str]) -> str | None:
    """The follow-up question to ask, or None if the question is clear enough to retrieve."""
    if _PRODUCT.search(question) or _DOC_ID.search(question):
        return None
    lowered = " ".join(question.lower().split())
    if any(topic.lower() in lowered for topic in cross_product_topics):
        return None
    return FOLLOW_UP
