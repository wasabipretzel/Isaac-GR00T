"""New-file-only GR00T DiT composition with a P1 V3 Jump insertion."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch
from torch import Tensor
from torch.nn import functional as F
from gr00t.model.action_head.cross_attention_dit import DiT
from jump_module import JumpAdapterInput, JumpControls
from .jump_action_tokens import GR00TActionTokenJump, JumpInsertion

@dataclass(frozen=True)
class GR00TJumpRuntimeInput:
    initial_z: Tensor
    condition_context: Tensor
    t_continuous: Tensor
    edge_dt_seconds: Tensor
    edge_valid_mask: Tensor
    boundary_target: Tensor | None = None
    teacher_ratio: float | Tensor = 0.0
    controls: JumpControls = JumpControls()

class JumpDiT(DiT):
    """Reproduce vanilla DiT and insert Jump after the configured block."""
    def __init__(self, *args, jump_adapter, insertion_after_block: int = 11,
                 action_horizon: int = 16, **kwargs):
        super().__init__(*args, **kwargs)
        if insertion_after_block < 0 or insertion_after_block >= len(self.transformer_blocks):
            raise ValueError("Jump insertion block is outside the DiT block range")
        self.jump_adapter = jump_adapter
        self.jump = GR00TActionTokenJump(jump_adapter, JumpInsertion(
            after_block=insertion_after_block, action_horizon=action_horizon))
        self.insertion_after_block = insertion_after_block
        self.last_jump_output = None

    def forward(self, hidden_states: Tensor, encoder_hidden_states: Tensor,
                timestep: Optional[Tensor] = None,
                encoder_attention_mask: Optional[Tensor] = None,
                return_all_hidden_states: bool = False,
                jump_runtime: GR00TJumpRuntimeInput | None = None,
                *, jump_bypass: bool = False):
        if jump_runtime is None and not jump_bypass:
            raise RuntimeError("JumpDiT requires reviewed causal history runtime input")
        temb = self.timestep_encoder(timestep)
        hidden_states = hidden_states.contiguous()
        encoder_hidden_states = encoder_hidden_states.contiguous()
        all_hidden_states = [hidden_states]
        self.last_jump_output = None
        for idx, block in enumerate(self.transformer_blocks):
            if self.training and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(
                    block, hidden_states, None,
                    None if idx % 2 == 1 and self.config.interleave_self_attention
                    else encoder_hidden_states,
                    None, temb)
            elif idx % 2 == 1 and self.config.interleave_self_attention:
                hidden_states = block(hidden_states, attention_mask=None,
                    encoder_hidden_states=None, encoder_attention_mask=None, temb=temb)
            else:
                hidden_states = block(hidden_states, attention_mask=None,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=None, temb=temb)
            if idx == self.insertion_after_block and not jump_bypass:
                assert jump_runtime is not None
                hidden_states, self.last_jump_output = self.jump(
                    hidden_states, initial_z=jump_runtime.initial_z,
                    condition_context=jump_runtime.condition_context,
                    t_continuous=jump_runtime.t_continuous,
                    edge_dt_seconds=jump_runtime.edge_dt_seconds,
                    edge_valid_mask=jump_runtime.edge_valid_mask,
                    boundary_target=jump_runtime.boundary_target,
                    teacher_ratio=jump_runtime.teacher_ratio,
                    controls=jump_runtime.controls)
            all_hidden_states.append(hidden_states)
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        projected = self.proj_out_2(hidden_states)
        return (projected, all_hidden_states) if return_all_hidden_states else projected
