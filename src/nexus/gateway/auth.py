"""API-key authentication. Keys map to a Principal; the map comes from settings."""

import hmac
from collections.abc import Mapping

from nexus.gateway.principal import Principal


class ApiKeyAuthenticator:
    def __init__(self, keys: Mapping[str, Principal]) -> None:
        self._keys = dict(keys)

    def authenticate(self, api_key: str | None) -> Principal | None:
        if not api_key:
            return None
        found: Principal | None = None
        for known, principal in self._keys.items():  # compare every key: no early exit on a match
            if hmac.compare_digest(known.encode(), api_key.encode()):
                found = principal
        return found
