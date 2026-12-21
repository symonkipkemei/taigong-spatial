"""Track A keyframes: generate the hero image from text, then remove one stage's change per edit."""

from __future__ import annotations

from typing import Dict, List

from ....common.adapters.generators.image_edit.interfaces import ImageEdit
from ....common.adapters.generators.image_gen.interfaces import ImageGen
from ....common.models.run import Step
from ....common.models.spec import Spec
from ....common.services.sources.interfaces import HERO, KeyframeSource, keyframe_key

KEEP = ("Keep the camera, framing, lighting, sky, terrain, vegetation and every other element "
        "exactly as they are.")


def undo_instruction(stage) -> str:
    """The edit that takes this stage away. Write `undo` in the spec when "Remove {adds}" reads
    badly to an editor (a colour change cannot be "removed"; several changes need verbs)."""
    text = stage.undo or f"Remove {stage.adds}."
    return text if text.endswith(".") else text + "."


class BackwardEditChain(KeyframeSource):
    def __init__(self, image_gen: ImageGen, editor: ImageEdit) -> None:
        self.image_gen, self.editor = image_gen, editor

    def plan(self, spec: Spec, brief: str) -> List[Step]:
        final = spec.final
        steps = [Step(
            key=HERO, kind="hero", stage=final.id,
            prompt=(f"{brief}. Construction complete: {final.adds}. {spec.camera} "
                    f"{spec.style}. Photorealistic, no people, no vehicles.").strip(),
            expect=f"The finished building as briefed: {brief}",
        )]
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

    def describe(self, step: Step) -> Dict[str, str]:
        return (self.image_gen if step.kind == "hero" else self.editor).describe()

    def generate(self, step: Step, spec: Spec, inputs: Dict[str, str], seed: int, width: int,
                 height: int, out_path: str) -> str:
        if step.kind == "hero":
            return self.image_gen.generate(step.prompt, seed, width, height, out_path).path
        return self.editor.edit(inputs["source"], step.prompt, seed, width, height, out_path).path
