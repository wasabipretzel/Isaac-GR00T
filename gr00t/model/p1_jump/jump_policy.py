"""Distinct stateful policy identity for the future GR00T Jump rollout host."""
from gr00t.model.policy import Gr00tPolicy
class JumpGr00tPolicy(Gr00tPolicy):
    def _load_model(self, model_path):
        raise RuntimeError("Jump policy loading is blocked until executed-segment history is integrated")
