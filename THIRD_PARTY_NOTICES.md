# Third-party resources

This research uses the following external projects. Their code and datasets remain subject to their respective terms. This repository does not assign a new license to upstream resources.

| Resource | Use in this project |
|---|---|
| [robomimic](https://github.com/ARISE-Initiative/robomimic) | BC-RNN, data utilities, checkpoint policy interfaces |
| [robosuite](https://github.com/ARISE-Initiative/robosuite) | Lift environment and task success |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Physics and rendering backend |
| [robomimic datasets](https://huggingface.co/datasets/robomimic/robomimic_datasets) | PH training/validation and MH external evaluation |
| [RoboSaGA](https://github.com/Zheyu-Zhuang/RoboSaGA) | Lighting-only diffuse randomization rule, independently ported to the experiment environment |
| RoboSplat | Initial research direction and observation augmentation reference; no 3D Gaussian rendering run in this study |

No upstream repository or raw dataset is vendored here. The source URL, retrieval date and hash for the referenced lighting function are retained in `research/research_completion_20261120/upstream/source_provenance.json`.

No repository-wide open-source license has been selected for the original research artifacts. Public visibility alone should not be treated as an additional license grant.
