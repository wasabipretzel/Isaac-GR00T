"""New-file-only GR00T flow-matching head with a P1 V3 Jump DiT."""
from __future__ import annotations
from copy import deepcopy
from gr00t.model.action_head.flow_matching_action_head import FlowmatchingActionHead
from .jump_cross_attention_dit import JumpDiT
from .jump_factory import GR00TJumpAdapterConfig, build_gr00t_jump_adapter

class JumpFlowmatchingActionHead(FlowmatchingActionHead):
    history_feature_contract = "unresolved_fail_closed"
    def __init__(self, config, *, jump_adapter_config: GR00TJumpAdapterConfig):
        super().__init__(config)
        vanilla_model = self.model
        adapter = build_gr00t_jump_adapter(jump_adapter_config)
        self.model = JumpDiT(**dict(config.diffusion_model_cfg), jump_adapter=adapter,
            insertion_after_block=11, action_horizon=16)
        base_result = self.model.load_state_dict(vanilla_model.state_dict(), strict=False)
        if base_result.unexpected_keys:
            raise RuntimeError(f"unexpected vanilla DiT keys: {base_result.unexpected_keys}")
        allowed = "jump_adapter."
        if not base_result.missing_keys or any(
                not name.startswith(allowed) for name in base_result.missing_keys):
            raise RuntimeError(f"invalid Jump-only missing keys: {base_result.missing_keys}")

    @classmethod
    def from_vanilla(cls, vanilla, *, jump_adapter_config):
        jump = cls(deepcopy(vanilla.config), jump_adapter_config=jump_adapter_config)
        result = jump.load_state_dict(vanilla.state_dict(), strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f"unexpected base action-head keys: {result.unexpected_keys}")
        allowed = "model.jump_adapter."
        if not result.missing_keys or any(
                not name.startswith(allowed) for name in result.missing_keys):
            raise RuntimeError(f"base/Jump key delta violates allowlist: {result.missing_keys}")
        return jump

    def forward(self, backbone_output, action_input):
        raise RuntimeError("GR00T Jump training requires a reviewed per-frame history feature contract")
    def get_action(self, backbone_output, action_input):
        raise RuntimeError("GR00T Jump rollout requires stateful executed-segment history")

def freeze_jump_adapter_only(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    selected=[]
    for name, parameter in model.named_parameters():
        if ".jump_adapter." in name:
            parameter.requires_grad_(True); selected.append(name)
    if not selected:
        raise RuntimeError("no GR00T Jump adapter parameters found")
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and ".jump_adapter." not in name:
            raise RuntimeError(f"adapter-only allowlist violation: {name}")
    for module in model.modules(): module.eval()
    for name,module in model.named_modules():
        if ".jump_adapter" in name: module.train()
    return selected
