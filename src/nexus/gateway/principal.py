"""Who is calling: a user id and the access group that filters their retrieval."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

AccessGroup = Literal["retail", "underwriting", "compliance"]


class Principal(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    access_group: AccessGroup
