"""The build sequence written by the spec-writer LLM from the text brief."""

from __future__ import annotations

from typing import Optional

from ....common.adapters.llm.interfaces import Llm
from ....common.models.io import spec_from_dict
from ....common.models.spec import Spec
from ....common.models.usage import call_context
from ....common.services.sources.interfaces import StageSource

SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "camera": {"type": "string"},
        "style": {"type": "string"},
        "stages": {
            "type": "array",
            "minItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "adds": {"type": "string"},
                    "motion": {"type": ["string", "null"]},
                },
                "required": ["id", "adds", "motion"],
            },
        },
    },
    "required": ["camera", "style", "stages"],
}

RULES = """Write the build sequence for an AI-generated construction timelapse.
Rules:
- Stages in build order, from an empty site to the finished building. 6-12 stages.
- One visible change per stage. `adds` describes only what is new or changed versus the
  previous stage, as it looks from the camera (it is also used as a "remove ..." edit).
- `motion` describes the workers and machines doing that stage's work; null for the first stage.
- ids: s00_site, s01_..., snake_case.
- `camera`: one locked viewpoint used for every image (height, lens, angle, light, setting).
- Nothing built may disappear later. Respect construction order (support before what it carries).
"""


class FromBrief(StageSource):
    def __init__(self, llm: Llm) -> None:
        self.llm = llm

    def stages(self, brief: str) -> Optional[Spec]:
        with call_context(role="spec_writer", step="spec"):
            reply = self.llm.complete(f"{RULES}\nBrief: {brief}", schema=SPEC_SCHEMA)
        if reply.pending or not reply.data:
            return None
        return spec_from_dict(reply.data)
