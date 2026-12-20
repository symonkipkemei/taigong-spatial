"""Track A keyframes: start from the hero image and remove one stage's change per edit."""

from __future__ import annotations

from typing import Dict, List

from ....adapters.generators.image_edit.interfaces import ImageEdit
from ....models.run import Step
from ....models.spec import Spec
from ..interfaces import KeyframeSource, keyframe_key

KEEP = ("Keep the camera, framing, lighting, sky, terrain, vegetation and every other element "
        "exactly as they are.")


def undo_instruction(stage) -> str:
    """The edit that takes this stage away. Write `undo` in the spec when "Remove {adds}" reads
    badly to an editor (a colour change cannot be "removed"; several changes need verbs)."""
    text = stage.undo or f"Remove {stage.adds}."
    return text if text.endswith(".") else text + "."


class BackwardEditChain(KeyframeSource):
    def __init__(self, editor: ImageEdit) -> None:
        self.editor = editor

    def plan(self, spec: Spec) -> List[Step]:
        steps = []
        for i in range(len(spec.stages) - 2, -1, -1):   # backwards: the stage before the final first
            here, after = spec.stages[i], spec.stages[i + 1]
            steps.append(Step(
                key=keyframe_key(spec, i), kind="keyframe", stage=here.id,
                inputs={"source": keyframe_key(spec, i + 1)},
                prompt=f"{undo_instruction(after)} {KEEP}",
                expect=(f"Construction state '{here.id}': {here.adds}. "
                        f"It must NOT show: {after.adds}."),
            ))
        return steps

    def generate(self, step: Step, inputs: Dict[str, str], seed: int, width: int, height: int,
                 out_path: str) -> str:
        return self.editor.edit(inputs["source"], step.prompt, seed, width, height, out_path).path
