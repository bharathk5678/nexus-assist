"""Invented customers and credit scores, shared by the fake MCP server and the in-process fake."""

AS_OF_DATE = "2026-12-14"

# Ten invented customers. None of these is a real person or score.
CREDIT_SCORES: dict[str, int] = {
    "CUST-100001": 742,
    "CUST-100002": 688,
    "CUST-100003": 615,
    "CUST-100004": 801,
    "CUST-100005": 574,
    "CUST-100006": 659,
    "CUST-100007": 723,
    "CUST-100008": 702,
    "CUST-100009": 631,
    "CUST-100010": 768,
}
