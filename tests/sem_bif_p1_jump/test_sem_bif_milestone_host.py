from __future__ import annotations
import gymnasium as gym
import numpy as np
from gr00t.eval.sem_bif_milestone_host import GR00TMilestoneMultiStepWrapper

class FakePhysicalEnv(gym.Env):
    observation_space = gym.spaces.Dict({
        "video.image": gym.spaces.Box(0,255,(2,2,3),dtype=np.uint8),
        "state.pose": gym.spaces.Box(-1,1,(2,),dtype=np.float32)})
    action_space = gym.spaces.Dict({"action": gym.spaces.Box(-1,1,(1,),dtype=np.float32)})
    def __init__(self): self.calls=[]; self.finalized=0
    def begin_policy_call(self, call, length): self.calls.append((call,length))
    def finalize_milestone_episode(self, metadata):
        self.finalized += 1
        return {"summary":{"physical_step_count":metadata["executed_physical_steps"]}}
    def reset(self, **kwargs): return self.obs(), {}
    def step(self, action): return self.obs(), 0.0, False, False, {"success":False}
    @staticmethod
    def obs(): return {"video.image":np.zeros((2,2,3),dtype=np.uint8),
                       "state.pose":np.zeros((2,),dtype=np.float32)}

def test_chunk_metadata_and_horizon_finalization():
    physical=FakePhysicalEnv()
    wrapper=GR00TMilestoneMultiStepWrapper(
        physical, video_delta_indices=np.array([0]), state_delta_indices=np.array([0]),
        n_action_steps=2, max_episode_steps=2)
    wrapper.reset()
    _,_,terminated,_,info=wrapper.step({"action":np.zeros((2,1),dtype=np.float32)})
    assert bool(terminated)
    assert physical.calls == [(1,2)]
    assert physical.finalized == 1
    assert info["milestone_outcome"]["summary"]["physical_step_count"] == 2
