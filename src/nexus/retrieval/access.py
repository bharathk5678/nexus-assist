"""Access rules: which stored access groups each asker group may read."""

_VISIBLE: dict[str, frozenset[str]] = {
    "retail": frozenset({"retail"}),
    "underwriting": frozenset({"retail", "underwriting"}),
    "compliance": frozenset({"retail", "compliance"}),
}


def allowed_groups(asker_group: str) -> frozenset[str]:
    """Groups an asker may see. Unknown askers are rejected rather than given a default."""
    try:
        return _VISIBLE[asker_group]
    except KeyError:
        raise ValueError(f"unknown access group: {asker_group!r}") from None
