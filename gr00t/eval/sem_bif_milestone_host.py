"""GR00T host adapters for the policy-independent P1 v3 milestone evaluator."""
from __future__ import annotations
import copy
from dataclasses import dataclass
from typing import Any, Mapping
import gymnasium as gym
from gr00t.eval.wrappers.multistep_wrapper import MultiStepWrapper
from robocasa_milestones.contracts import EpisodeContext
from robocasa_milestones.engine import MilestoneEpisodeTracker
from robocasa_milestones.loader import load_milestone_spec
from robocasa_milestones.robocasa_state import resolve_raw_task_env
from robocasa_milestones.serialization import write_episode_artifacts

V3_MILESTONE_SOURCE_SHA = "4f04678957053a4c0ec4d2f0bac74f0cc9208dc5"
GET_TOASTED_BREAD_CONTRACT = {
    "enabled": True, "required": True,
    "spec_target": "robocasa_milestones.specs.get_toasted_bread_v1:GetToastedBreadV1Spec",
    "expected_task_name": "GetToastedBread",
    "expected_spec_id": "robocasa365/GetToastedBread/physical_milestones",
    "expected_spec_version": "1.1.0",
    "environment_source_revision": "9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10",
}

@dataclass(frozen=True)
class MilestoneRuntimeConfig:
    fixed_horizon: int
    environment_seed: int | None = None
    reset_mode: str = "generated_seed"
    artifact_dir: str | None = None
    environment_index: int = 0
    environment_stride: int = 1

class GR00TMilestonePhysicalStepWrapper(gym.Wrapper):
    """Sample the v3 evaluator after every committed GR00T physical action."""
    def __init__(self, env: gym.Env, *, runtime: MilestoneRuntimeConfig,
                 contract: Mapping[str, Any] = GET_TOASTED_BREAD_CONTRACT) -> None:
        super().__init__(env)
        self.contract, self.runtime = dict(contract), runtime
        if not self.contract.get("enabled") or not self.contract.get("required"):
            raise ValueError("GR00T milestone evaluation must be enabled and fail-closed")
        spec = load_milestone_spec(
            str(self.contract["spec_target"]),
            expected_task_name=str(self.contract["expected_task_name"]),
            expected_spec_id=str(self.contract["expected_spec_id"]),
            expected_spec_version=str(self.contract["expected_spec_version"]),
        )
        self.tracker = MilestoneEpisodeTracker(spec, fixed_horizon=runtime.fixed_horizon)
        self.episode_active = False
        self.last_outcome = None
        self.policy_call = self.offset_within_chunk = None
        self.episode_index = 0

    def begin_policy_call(self, policy_call: int, proposed_chunk_length: int) -> None:
        if policy_call <= 0 or proposed_chunk_length < 0:
            raise ValueError("invalid GR00T policy-call metadata")
        self.policy_call, self.offset_within_chunk = int(policy_call), 0

    def reset(self, **kwargs):
        if self.episode_active:
            raise RuntimeError("finalize milestone episode before reset")
        transition = super().reset(**kwargs)
        context = EpisodeContext(
            task_name=str(self.contract["expected_task_name"]),
            task_spec_id=str(self.contract["expected_spec_id"]),
            task_spec_version=str(self.contract["expected_spec_version"]),
            environment_source_revision=str(self.contract["environment_source_revision"]),
            reset_mode=self.runtime.reset_mode,
            max_physical_steps=self.runtime.fixed_horizon,
            environment_seed=self.runtime.environment_seed,
            extra={"policy_family": "GR00T-N1.5", "milestone_source_sha": V3_MILESTONE_SOURCE_SHA,
                   "state_backend": "robocasa_raw_simulator_state"},
        )
        self.tracker.reset(resolve_raw_task_env(self.env), context)
        self.episode_active, self.last_outcome = True, None
        self.policy_call = self.offset_within_chunk = None
        return transition

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        row = self.tracker.observe_after_committed_step(
            resolve_raw_task_env(self.env),
            action_metadata={"policy_call": self.policy_call,
                             "offset_within_executed_chunk": self.offset_within_chunk},
            official_success=bool(info.get("success", False)),
        )
        if self.offset_within_chunk is not None:
            self.offset_within_chunk += 1
        enriched = dict(info)
        enriched.update({"milestone_physical_step": row["physical_step"],
                         "milestone_valid_progress_count": row["valid_progress_count"],
                         "milestone_linear_prefix_depth": row["linear_prefix_depth"]})
        return observation, reward, terminated, truncated, enriched

    def finalize_milestone_episode(self, termination_metadata=None):
        if not self.episode_active:
            if self.last_outcome is None:
                raise RuntimeError("no active or finalized milestone episode")
            return copy.deepcopy(self.last_outcome)
        self.last_outcome = self.tracker.finalize(
            resolve_raw_task_env(self.env), termination_metadata=termination_metadata)
        self.episode_active = False
        if self.runtime.artifact_dir is not None:
            artifact_index = (self.runtime.environment_index +
                              self.episode_index * self.runtime.environment_stride)
            write_episode_artifacts(
                self.runtime.artifact_dir, episode_index=artifact_index,
                summary=self.last_outcome["summary"], trace=self.last_outcome["trace"])
            self.episode_index += 1
        return copy.deepcopy(self.last_outcome)

class GR00TMilestoneMultiStepWrapper(MultiStepWrapper):
    """Expose chunk boundaries and finalize before vector autoreset."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy_call = 0
    def reset(self, **kwargs):
        self.policy_call = 0
        return super().reset(**kwargs)
    def step(self, action):
        self.policy_call += 1
        begin = _find_inner(self.env, "begin_policy_call")
        if begin is None:
            raise RuntimeError("required GR00T milestone physical-step wrapper is missing")
        begin(self.policy_call, len(next(iter(action.values()))))
        observation, reward, terminated, truncated, info = super().step(action)
        if bool(terminated) or bool(truncated):
            finalize = _find_inner(self.env, "finalize_milestone_episode")
            if finalize is None:
                raise RuntimeError("required GR00T milestone finalizer is missing")
            info = dict(info)
            info["milestone_outcome"] = finalize({
                "terminated": bool(terminated), "truncated": bool(truncated),
                "executed_physical_steps": len(self.reward)})
        return observation, reward, terminated, truncated, info

def _find_inner(env: Any, name: str):
    current, visited = env, set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        method = getattr(current, name, None)
        if callable(method):
            return method
        current = getattr(current, "env", None)
    return None
