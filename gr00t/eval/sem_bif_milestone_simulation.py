"""Fail-closed GR00T simulation client with P1 v3 physical milestones."""
from __future__ import annotations
import argparse
import json
from functools import partial
from pathlib import Path
import gymnasium as gym
import robocasa  # noqa: F401
from gr00t.eval.simulation import SimulationConfig, SimulationInferenceClient
from gr00t.eval.wrappers.video_recording_wrapper import VideoRecorder, VideoRecordingWrapper
from gr00t.eval.sem_bif_milestone_host import (GR00TMilestoneMultiStepWrapper,
    GR00TMilestonePhysicalStepWrapper, MilestoneRuntimeConfig,
    V3_MILESTONE_SOURCE_SHA)
from robocasa_milestones.serialization import sha256_file, write_manifest

class MilestoneSimulationInferenceClient(SimulationInferenceClient):
    def __init__(self, *args, milestone_output_dir: str | Path, **kwargs):
        super().__init__(*args, **kwargs)
        self.milestone_output_dir = str(Path(milestone_output_dir).resolve())
    def setup_environment(self, config: SimulationConfig) -> gym.vector.VectorEnv:
        fns=[partial(_create_single_milestone_env, config=config, idx=i,
                     artifact_dir=self.milestone_output_dir) for i in range(config.n_envs)]
        if config.n_envs == 1:
            return gym.vector.SyncVectorEnv(fns)
        return gym.vector.AsyncVectorEnv(fns, shared_memory=False, context="spawn")
    def run_simulation(self, config: SimulationConfig):
        result=super().run_simulation(config)
        self._write_manifest(config)
        return result
    def _write_manifest(self, config: SimulationConfig):
        root=Path(self.milestone_output_dir)/"milestones"
        episodes=[]
        for summary_path in sorted(root.glob("episode_*.summary.json")):
            stem=summary_path.name.removesuffix(".summary.json")
            trace_path=root/f"{stem}.trace.jsonl"
            summary=json.loads(summary_path.read_text())
            episodes.append({"episode_index":int(stem.split("_")[-1]),
                "summary_path":str(summary_path), "summary_sha256":sha256_file(summary_path),
                "trace_path":str(trace_path), "trace_sha256":sha256_file(trace_path),
                "trace_row_count":sum(1 for _ in trace_path.open()),
                "task_spec_id":summary["task_spec_id"],
                "task_spec_version":summary["task_spec_version"], "status":"succeeded"})
        if len(episodes) < config.n_episodes:
            raise RuntimeError(f"required milestone outcomes missing: {len(episodes)} < {config.n_episodes}")
        write_manifest(self.milestone_output_dir, episodes=episodes[:config.n_episodes],
            source_provenance={"policy_family":"GR00T-N1.5",
                               "milestone_source_sha":V3_MILESTONE_SOURCE_SHA})

def _create_single_milestone_env(config: SimulationConfig, idx: int, artifact_dir: str):
    env=gym.make(config.env_name, split=config.split, enable_render=True)
    env=GR00TMilestonePhysicalStepWrapper(env, runtime=MilestoneRuntimeConfig(
        fixed_horizon=int(config.multistep.max_episode_steps),
        artifact_dir=artifact_dir, environment_index=idx,
        environment_stride=config.n_envs))
    if config.video.video_dir is not None:
        recorder=VideoRecorder.create_h264(fps=config.video.fps, codec=config.video.codec,
            input_pix_fmt=config.video.input_pix_fmt, crf=config.video.crf,
            thread_type=config.video.thread_type, thread_count=config.video.thread_count)
        env=VideoRecordingWrapper(env, recorder, video_dir=Path(config.video.video_dir),
                                  steps_per_render=config.video.steps_per_render)
    return GR00TMilestoneMultiStepWrapper(env,
        video_delta_indices=config.multistep.video_delta_indices,
        state_delta_indices=config.multistep.state_delta_indices,
        n_action_steps=config.multistep.n_action_steps,
        max_episode_steps=config.multistep.max_episode_steps)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--env-name", default="robocasa/GetToastedBread")
    parser.add_argument("--split", default="target")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--action-steps", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=3000)
    parser.add_argument("--output-dir", type=Path, required=True)
    args=parser.parse_args()
    from gr00t.eval.simulation import MultiStepConfig, VideoConfig
    cfg=SimulationConfig(env_name=args.env_name, split=args.split,
        n_episodes=args.episodes, n_envs=args.envs,
        video=VideoConfig(video_dir=str(args.output_dir/"videos")),
        multistep=MultiStepConfig(n_action_steps=args.action_steps,
                                  max_episode_steps=args.horizon))
    client=MilestoneSimulationInferenceClient(host=args.host, port=args.port,
                                               milestone_output_dir=args.output_dir)
    client.run_simulation(cfg)
if __name__ == "__main__": main()
