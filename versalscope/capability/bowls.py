"""Three isolated bowl cases sharing native geometry and one measured source.

Generated cards remain development candidates until their own replay/goal
evidence is reviewed; generating these definitions does not qualify them.
"""
from copy import deepcopy

from .catalog import native, validate
from .temporal import motion_spec


def following(label="bowl2", side="right"):
    return motion_spec(label, side, max_gripper_open=.85)


def settled(label):
    return dict(kind="object_settled", label=label, window_steps=12,
                max_translation_m=.005, max_rotation_deg=5)


def stack_goal():
    return [native("is_stacked", label_list=["bowl1", "bowl2"], xy_threshold=.04, in_order=True),
            native("is_axis_up", label="bowl1", axis=[0,0,1], threshold=7),
            native("is_axis_up", label="bowl2", axis=[0,0,1], threshold=45),
            native("is_all_gripper_open", open_threshold=.8)]


def build(held_prefixes, recovery_prefixes):
    if not held_prefixes or set(held_prefixes) != set(recovery_prefixes):
        raise ValueError("Grasp/place/recovery require the same frozen identity set")
    def card(identifier, caption, phases, initialization):
        value = dict(id=identifier, task="stack_bowls", layer="execution", skill=identifier,
                     score_scope="custom_subtask", caption=caption, phases=phases,
                     initialization=initialization, readiness="implemented_unvalidated",
                     split="development_exposure_unknown", control_steps=200, hold_steps=1,
                     constraints=[dict(kind="object_still", label="bowl0", tolerance_m=.025)],
                     capabilities={"execution":["stack"]},
                     outcome_note="Prepared isolated operation; motion evidence is not contact certification. Physical and public-RGB review required.")
        validate(value, {"stack_bowls"})
        return value
    upright = [native("is_axis_up", label=f"bowl{i}", axis=[0,0,1], threshold=7) for i in range(3)]
    grasp = card("bowls-grasp", "The right robot gripper picks up the bowl nearest it and lifts it off the table.",
                 [[following()]], dict(kind="native_reset", preconditions=upright))
    place = card("bowls-place-held", "The right robot gripper places the bowl it is holding onto the upright center bowl and releases it into a stable stack.",
                 [stack_goal()+[settled("bowl1"), settled("bowl2")]],
                 dict(kind="native_prefix", by_identity=held_prefixes, max_steps=400,
                      postconditions=[following(), native("is_axis_up",label="bowl1",axis=[0,0,1],threshold=7),
                                      dict(kind="not",conditions=[native("is_stacked",label_list=["bowl1","bowl2"],xy_threshold=.04,in_order=True)])]))
    recovery = card("bowls-recover-misplaced", "Recover the tilted pair of bowls in the center: make the bottom bowl upright and stack the upper bowl securely on it, then open the grippers.",
                    [stack_goal()+[settled("bowl1"), settled("bowl2")]],
                    dict(kind="native_prefix", by_identity=recovery_prefixes, max_steps=400,
                         postconditions=[settled("bowl1"), settled("bowl2"),
                            native("is_all_gripper_open", open_threshold=.8),
                            dict(kind="not", conditions=[dict(kind="all", conditions=stack_goal())])]))
    grasp["capabilities"] = {"execution":["stable_grasp"]}
    recovery["capabilities"] = {"recovery":["misplacement"]}
    return [grasp, place, recovery]


def inspection(card, identifier):
    """Test the SAME initialization with one hold-current step, not policy skill."""
    result = deepcopy(card)
    result.update(id=identifier, skill="preparation_interface_only", control_steps=1, hold_steps=1,
                  allow_initial_goal=True, capabilities={}, constraints=[],
                  caption="Keep both arms still for this preparation-interface check.",
                  phases=[[dict(kind="arm_still",side="left"),dict(kind="arm_still",side="right")]],
                  outcome_note="Preparation-only check. Not a model score or task success witness.")
    return result
