"""Construct the exact P1 V3 portable adapter for the GR00T host."""
from __future__ import annotations
from dataclasses import dataclass
from jump_module import (CausalHistoryConfig, CausalHistoryEncoder, HostConditionBridge,
    HostConditionBridgeConfig, HostFeedbackBridge, HostFeedbackBridgeConfig,
    JumpAdapter, JumpDynamicsConfig, JumpDynamicsCore)

@dataclass(frozen=True)
class GR00TJumpAdapterConfig:
    host_hidden_dim: int
    context_dim: int
    history_feature_dim: int
    action_dim: int
    latent_dim: int = 32
    condition_dim: int = 64
    bridge_hidden_dim: int = 256
    dynamics_hidden_dim: int = 128
    history_model_dim: int = 128
    history_layers: int = 2
    history_backend: str = "selective_ssm"

def build_gr00t_jump_adapter(cfg: GR00TJumpAdapterConfig) -> JumpAdapter:
    if cfg.context_dim <= 0 or cfg.history_feature_dim <= 0:
        raise ValueError("reviewed GR00T context and history feature dimensions are required")
    return JumpAdapter(
        condition_bridge=HostConditionBridge(HostConditionBridgeConfig(
            host_hidden_dim=cfg.host_hidden_dim, context_dim=cfg.context_dim,
            flow_condition_dim=cfg.condition_dim, jump_condition_dim=cfg.condition_dim,
            hidden_dim=cfg.bridge_hidden_dim)),
        dynamics=JumpDynamicsCore(JumpDynamicsConfig(
            latent_dim=cfg.latent_dim, flow_condition_dim=cfg.condition_dim,
            jump_condition_dim=cfg.condition_dim, hidden_dim=cfg.dynamics_hidden_dim)),
        feedback_bridge=HostFeedbackBridge(HostFeedbackBridgeConfig(
            latent_dim=cfg.latent_dim, host_hidden_dim=cfg.host_hidden_dim,
            hidden_dim=cfg.bridge_hidden_dim)),
        history_encoder=CausalHistoryEncoder(CausalHistoryConfig(
            feature_dim=cfg.history_feature_dim, action_dim=cfg.action_dim,
            model_dim=cfg.history_model_dim, latent_dim=cfg.latent_dim,
            num_layers=cfg.history_layers, backend=cfg.history_backend)))
