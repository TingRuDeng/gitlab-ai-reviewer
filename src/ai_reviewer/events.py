from typing import Literal

from pydantic import BaseModel, Field

_MAX_GITLAB_ID = (1 << 63) - 1


class LastCommit(BaseModel):
    id: str = Field(pattern=r"^[0-9a-f]{40}$")


class MergeRequestAttributes(BaseModel):
    # iid is the only payload field no allowlist constrains, and it is
    # interpolated into GitLab request paths, so bound it here.  The
    # reconciliation path already rejects a non-positive iid.
    iid: int = Field(gt=0, le=_MAX_GITLAB_ID)
    action: str
    state: str
    draft: bool
    target_branch: str
    last_commit: LastCommit


class Project(BaseModel):
    id: int = Field(gt=0, le=_MAX_GITLAB_ID)


class MergeRequestPayload(BaseModel):
    object_kind: Literal["merge_request"]
    project: Project
    object_attributes: MergeRequestAttributes
