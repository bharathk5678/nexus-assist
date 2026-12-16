"""Topic check: the service answers mortgage and auto loan policy questions only.

Rule-based: a question is on topic if it uses specific lending vocabulary or names a policy
document id. Generic words (rate, fee, term, policy) are left out on purpose, because they
appear in plenty of off-topic questions. Each question is judged alone; follow-ups that carry no
lending word are refused until conversation context is wired in.
"""

import re

from nexus.customer.classifier import mentions_customer

_DOC_ID = re.compile(r"\b(?:HL|AL|CM)-\d{3}\b", re.IGNORECASE)
_WORDS = re.compile(r"[a-z]+")

LENDING_TERMS = frozenset(
    {
        "loan", "loans", "mortgage", "mortgages", "lending", "lender", "lenders", "borrower",
        "borrowers", "applicant", "applicants", "credit", "vehicle", "vehicles", "auto",
        "underwriting", "underwriter", "underwriters", "underwrite", "appraisal", "escrow",
        "fha", "conforming", "jumbo", "refinance", "refinancing", "dti", "ltv", "apr",
        "origination", "collateral", "lien", "debt", "downpayment", "preapproval",
        "heloc", "usda", "va", "condo", "condominium", "pmi", "mip", "equity", "reserves",
        "lock", "locks", "relock", "float", "foreclosure", "bankruptcy",
    }
)  # fmt: skip


def is_lending_topic(text: str) -> bool:
    if _DOC_ID.search(text) or mentions_customer(text):
        return True
    return any(word in LENDING_TERMS for word in _WORDS.findall(text.lower()))
