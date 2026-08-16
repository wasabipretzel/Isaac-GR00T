from __future__ import annotations
import torch
import pytest
from gr00t.model.action_head.cross_attention_dit import DiT
from gr00t.model.p1_jump.jump_cross_attention_dit import GR00TJumpRuntimeInput, JumpDiT
from gr00t.model.p1_jump.jump_factory import GR00TJumpAdapterConfig, build_gr00t_jump_adapter

def cfg():
    return dict(num_attention_heads=2, attention_head_dim=4, output_dim=3,
        num_layers=2, dropout=0.0, num_embeds_ada_norm=100,
        cross_attention_dim=8, interleave_self_attention=False,
        compute_dtype=torch.float32)

def adapter():
    return build_gr00t_jump_adapter(GR00TJumpAdapterConfig(
        host_hidden_dim=8, context_dim=3, history_feature_dim=5,
        action_dim=2, latent_dim=4, condition_dim=6,
        bridge_hidden_dim=8, dynamics_hidden_dim=8,
        history_model_dim=8, history_layers=1, history_backend="gru"))

def test_bypass_is_exact_vanilla_split_loop_parity():
    torch.manual_seed(4)
    vanilla=DiT(**cfg()).eval()
    jump=JumpDiT(**cfg(), jump_adapter=adapter(), insertion_after_block=0,
                 action_horizon=16).eval()
    missing,unexpected=jump.load_state_dict(vanilla.state_dict(), strict=False)
    assert not unexpected
    assert missing and all(name.startswith("jump_adapter.") or name.startswith("jump.jump_adapter.") for name in missing)
    hidden=torch.randn(2,19,8); context=torch.randn(2,4,8); time=torch.tensor([2,7])
    with torch.no_grad():
        expected=vanilla(hidden, context, timestep=time)
        actual=jump(hidden, context, timestep=time, jump_bypass=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

def test_active_zero_initialized_feedback_preserves_output_and_emits_trace():
    torch.manual_seed(5)
    jump=JumpDiT(**cfg(), jump_adapter=adapter(), insertion_after_block=0,
                 action_horizon=16).eval()
    hidden=torch.randn(2,19,8); context=torch.randn(2,4,8); time=torch.tensor([2,7])
    runtime=GR00TJumpRuntimeInput(initial_z=torch.zeros(2,4),
        condition_context=torch.randn(2,3), t_continuous=torch.tensor([.2,.7]),
        edge_dt_seconds=torch.ones(2,15)*.05,
        edge_valid_mask=torch.ones(2,15,dtype=torch.bool))
    with torch.no_grad():
        bypass=jump(hidden, context, timestep=time, jump_bypass=True)
        active=jump(hidden, context, timestep=time, jump_runtime=runtime)
    torch.testing.assert_close(active,bypass,rtol=0,atol=0)
    assert jump.last_jump_output is not None
    assert jump.last_jump_output.gate.shape == (2,15)
    assert torch.count_nonzero(jump.last_jump_output.feedback_residual)==0

def test_missing_history_runtime_fails_closed():
    jump=JumpDiT(**cfg(), jump_adapter=adapter(), insertion_after_block=0,
                 action_horizon=16)
    with pytest.raises(RuntimeError, match="causal history"):
        jump(torch.randn(1,19,8),torch.randn(1,4,8),timestep=torch.tensor([1]))

def test_unreviewed_zero_dimensional_contract_is_rejected():
    with pytest.raises(ValueError, match="reviewed GR00T"):
        build_gr00t_jump_adapter(GR00TJumpAdapterConfig(
            host_hidden_dim=8,context_dim=0,history_feature_dim=0,action_dim=2))


def test_public_jump_class_identities_import():
    from gr00t.model.p1_jump.jump_gr00t_n1 import JumpGR00TN15
    from gr00t.model.p1_jump.jump_policy import JumpGr00tPolicy
    from gr00t.model.p1_jump.jump_flow_matching_action_head import (
        JumpFlowmatchingActionHead,
    )
    assert JumpGR00TN15.architecture_id == "gr00t_n1_5_jump"
    assert JumpGr00tPolicy.__name__ == "JumpGr00tPolicy"
    assert JumpFlowmatchingActionHead.history_feature_contract == "unresolved_fail_closed"
