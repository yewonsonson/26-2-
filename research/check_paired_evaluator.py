"""CPU tests of state replay, input matching and result bookkeeping.

Uses a synthetic HDF5 archive and a tiny fake environment. No CUDA, MuJoCo or
robot policy is run, and none of these results are research performance.
"""
import importlib.util
import json
import tempfile
from pathlib import Path


def main():
    import h5py
    import numpy as np
    script = Path(__file__).with_name("evaluate_paired_checkpoints.py")
    compile(script.read_text(encoding="utf-8"), str(script), "exec")
    spec = importlib.util.spec_from_file_location("paired", script)
    paired = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paired)
    keys = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "agentview_image"]

    class FakeEnvironment:
        def reset_to(self, initial):
            self.state = initial["states"].copy()
            self.steps = 0
            return self.obs()

        def obs(self):
            return {"agentview_image": np.full((84,84,3), 100, dtype=np.uint8),
                    "robot0_eef_pos": np.array([self.state[0],0.,0.]),
                    "robot0_eef_quat": np.array([0.,0.,0.,1.]),
                    "robot0_gripper_qpos": np.array([0.,0.])}

        def get_state(self):
            return {"states": self.state.copy()}

        def is_success(self):
            return {"task": self.state[0] >= 0.4}

        def step(self, action):
            self.state[0] += action[0]
            self.steps += 1
            return self.obs(), float(self.is_success()["task"]), False, {}

        def render(self, **kwargs):
            return np.full((512,512,3), 100, dtype=np.uint8)

    class FakePolicy:
        def __init__(self, delta):
            self.delta = delta
            self.resets = 0

        def start_episode(self):
            self.resets += 1

        def __call__(self, ob):
            return np.array([self.delta,0,0,0,0,0,0], dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="paired_eval_check_") as tmp:
        path = Path(tmp)/"archive.hdf5"
        with h5py.File(path, "x") as f:
            data = f.create_group("data")
            data.attrs["env_args"] = json.dumps({"env_name":"Lift"})
            for i in range(3):
                group = data.create_group(f"demo_{i}")
                group.create_dataset("states", data=np.array([[i/10.,0.],[9.,9.]]))
                group.attrs["model_file"] = "<mujoco/>"
                if i == 1:
                    group.attrs["ep_meta"] = '{"test":1}'
        source_hash = paired.sha256_file(path)
        cases, env_meta = paired.load_initial_cases(path, 2)
        assert env_meta["env_name"] == "Lift" and len(cases)==2
        assert [c["case_id"] for c in cases]==["demo_0","demo_1"]
        assert not cases[0]["ep_meta_present"] and cases[1]["ep_meta_present"]
        assert cases[0]["state_sha256"] != cases[1]["state_sha256"]
        assert cases[0]["initial"]["states"][0] == 0
        env = FakeEnvironment()
        successful = FakePolicy(0.25)
        row, reference, frames = paired.evaluate_episode(successful, env, cases[0], keys, 5, capture_frames=True)
        assert row["success"] == 1 and row["steps"] == 2 and row["termination"] == "success"
        assert row["return"] == 1 and row["state_restore_max_abs_error"] == 0
        assert len(frames) == 2
        unsuccessful = FakePolicy(0.0)
        row2, ref2, _ = paired.evaluate_episode(unsuccessful, env, cases[0], keys, 5, reference=reference)
        assert row2["success"] == 0 and row2["steps"] == 5 and row2["termination"] == "horizon"
        assert row["initial_policy_observation_sha256"] == row2["initial_policy_observation_sha256"]
        assert successful.resets == unsuccessful.resets == 1
        assert cases[0]["initial"]["states"][0] == 0
        bad_ref={key:value.copy() for key,value in reference.items()}
        bad_ref["agentview_image"][0,0,0] += 1
        try:
            paired.evaluate_episode(successful, env, cases[0], keys, 5, reference=bad_ref)
            raise RuntimeError("Mismatched pixels were accepted")
        except AssertionError as exc:
            assert "Initial policy observation differs" in str(exc)
        class BadState(FakeEnvironment):
            def get_state(self):
                return {"states":self.state+0.01}
        try:
            paired.evaluate_episode(successful, BadState(), cases[0], keys, 5)
            raise RuntimeError("Mismatched state was accepted")
        except AssertionError as exc:
            assert "State restoration mismatch" in str(exc)
        try:
            paired.load_initial_cases(path, 4)
            raise RuntimeError("Insufficient cases accepted")
        except AssertionError as exc:
            assert "Only 3 archived" in str(exc)
        assert paired.sha256_file(path) == source_hash
    registry=json.loads(script.with_name("paired_eval_models.json").read_text())
    assert all(registry["models"][label]["role"] == "primary" for label in registry["default_models"])
    assert registry["models"]["fixed40"]["role"] == "diagnostic_only"
    assert registry["models"]["random40"]["role"] == "diagnostic_only"
    print("PASS: initial-state archive parsing and first-state selection; state/XML identity; RNN reset calls; state restoration checks; pixel/input mismatch refusal; success and timeout bookkeeping; source preservation; diagnostic roles.")
    print("NOT tested: real checkpoints, CUDA, MuJoCo reset/render behavior, video encoding, or robot success rates.")


if __name__ == "__main__":
    main()
