"""Distinct GR00T N1.5 + Jump model identity and strict base promotion."""
from gr00t.model.gr00t_n1 import GR00T_N1_5
from .action_head.jump_flow_matching_action_head import JumpFlowmatchingActionHead, freeze_jump_adapter_only
class JumpGR00TN15(GR00T_N1_5):
    architecture_id = "gr00t_n1_5_jump"
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        jump_cfg=kwargs.pop("jump_adapter_config", None)
        if jump_cfg is None:
            raise ValueError("jump_adapter_config is required")
        model=super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        model.action_head=JumpFlowmatchingActionHead.from_vanilla(
            model.action_head, jump_adapter_config=jump_cfg)
        model.jump_trainable_names=freeze_jump_adapter_only(model)
        return model
