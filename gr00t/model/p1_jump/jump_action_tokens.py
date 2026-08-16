from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from jump_module import JumpAdapter, JumpAdapterInput, JumpControls


@dataclass(frozen=True)
class JumpInsertion:
    after_block: int = 11
    action_horizon: int = 16


class GR00TActionTokenJump(nn.Module):
    """Apply Jump only to the trailing action tokens of a GR00T DiT sequence."""

    def __init__(self, jump_adapter: JumpAdapter, insertion: JumpInsertion = JumpInsertion()):
        super().__init__()
        # JumpDiT owns module registration; avoid duplicate state-dict namespaces.
        object.__setattr__(self, "jump_adapter", jump_adapter)
        self.insertion = insertion

    def forward(
        self, hidden_states: Tensor, *, initial_z: Tensor,
        condition_context: Tensor | None, t_continuous: Tensor,
        edge_dt_seconds: Tensor, edge_valid_mask: Tensor,
        boundary_target: Tensor | None = None, teacher_ratio: float | Tensor = 0.0,
        controls: JumpControls = JumpControls(),
    ):
        horizon = self.insertion.action_horizon
        if hidden_states.ndim != 3 or hidden_states.shape[1] <= horizon:
            raise ValueError("GR00T hidden_states must contain prefix plus 16 action tokens")
        if horizon != 16:
            raise ValueError("first GR00T Jump integration requires action_horizon=16")
        prefix = hidden_states[:, :-horizon]
        action = hidden_states[:, -horizon:]
        output = self.jump_adapter(JumpAdapterInput(
            action_hidden=action, initial_z=initial_z,
            condition_context=condition_context,
            noise_level=1 - t_continuous,
            edge_dt_seconds=edge_dt_seconds, edge_valid_mask=edge_valid_mask,
            boundary_target=boundary_target, teacher_ratio=teacher_ratio,
            controls=controls,
        ))
        return torch.cat((prefix, output.action_hidden), dim=1), output


def freeze_adapter_only(model: nn.Module, namespace: str = "jump_adapter") -> list[str]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    adapter = getattr(model, namespace)
    adapter.requires_grad_(True)
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not names or any(not name.startswith(namespace + ".") for name in names):
        raise RuntimeError(f"adapter-only allowlist violation: {names}")
    for module_name, module in model.named_modules():
        module.train(module_name == namespace or module_name.startswith(namespace + "."))
    return names
