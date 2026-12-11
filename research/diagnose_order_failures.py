"""Twelve bounded qualitative rollouts; preserve archive indices and use no extra renders."""
import argparse
import copy
import csv
import json
import random
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from evaluate_brightness_order import verify, metadata_snapshot, assert_matching_metadata
from evaluate_brightness_repeats import run_episode
from evaluate_paired_checkpoints import load_initial_cases, sha256_file, dispose_environment

KEYS=['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','agentview_image']
CASES=('demo_0','demo_3')
LABELS=('shuffled_seed2','brightening_seed2','darkening_seed2')


def diagnostic_record(item,result,trace_folder,trace_rows):
    # Both plan and rollout include case_id/factor. Check equality, then merge
    # with a dictionary literal; dict(**a, **b) rejects duplicate keyword names.
    assert all(item[key]==result[key] for key in set(item)&set(result)), 'Plan/result metadata mismatch'
    return {**item,**result,'trace_folder':trace_folder,
            'final_cube_center_above_table':trace_rows[-1]['cube_center_above_table'],
            'min_eef_cube_distance':min(r['eef_cube_distance'] for r in trace_rows)}


def read_geometry(env):
    """Read existing simulator arrays only; never forward/step/get_observation/render."""
    import numpy as np
    base=env
    for _ in range(8):
        if hasattr(base,'cube_body_id') and hasattr(base,'sim'):
            xyz=np.asarray(base.sim.data.body_xpos[base.cube_body_id],dtype=float).copy()
            table=float(base.model.mujoco_arena.table_offset[2])
            assert xyz.shape==(3,) and np.isfinite(xyz).all()
            return xyz,table
        base=getattr(base,'env',None)
        if base is None:break
    raise AssertionError('Lift cube geometry unavailable; do not add ground-truth values to policy input')


class Trace:
    def __init__(self,env):self.env=env;self.rows=[];self.frames=[]
    def __call__(self,event,step,raw,policy_input,action):
        import numpy as np
        assert list(policy_input)==KEYS and 'object' not in policy_input
        xyz,table=read_geometry(self.env)
        eef=np.asarray(raw['robot0_eef_pos']);gripper=np.asarray(raw['robot0_gripper_qpos'])
        assert eef.shape==(3,) and gripper.shape==(2,)
        row=dict(step=step,event=event,eef_x=float(eef[0]),eef_y=float(eef[1]),eef_z=float(eef[2]),
                 gripper_q0=float(gripper[0]),gripper_q1=float(gripper[1]),cube_x=float(xyz[0]),cube_y=float(xyz[1]),cube_z=float(xyz[2]),
                 cube_center_above_table=float(xyz[2]-table),eef_cube_distance=float(np.linalg.norm(eef-xyz)),
                 success=bool(self.env.is_success()['task']))
        for i in range(7):row[f'action_{i}']='' if action is None else float(action[i])
        self.rows.append(row);self.frames.append(policy_input['agentview_image'].copy())
    def save(self,folder):
        import numpy as np
        from PIL import Image
        folder.mkdir(parents=True,exist_ok=False)
        with (folder/'trace.csv').open('x',encoding='utf-8',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(self.rows[0]));writer.writeheader();writer.writerows(self.rows)
        np.savez_compressed(folder/'native_observations.npz',images=np.stack(self.frames),steps=np.array([r['step'] for r in self.rows]),
                            terminal=np.array([r['event']=='terminal_observation' for r in self.rows]))
        # Visualization encoding occurs AFTER the rollout. Native arrays remain lossless.
        selected=list(range(0,len(self.frames),2))
        if selected[-1]!=len(self.frames)-1:selected.append(len(self.frames)-1)
        frames=[Image.fromarray(self.frames[i]).resize((336,336),Image.Resampling.NEAREST) for i in selected]
        frames[0].save(folder/'policy_observations.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)
        Image.fromarray(self.frames[0]).save(folder/'initial_input.png')
        Image.fromarray(self.frames[-1]).save(folder/'terminal_observation.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path('brightness_order_evaluation_reference.json'))
    parser.add_argument('--initial-states',type=Path,default=Path('outputs/baseline_clean_eval_20261102_172658/rollouts.hdf5'))
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    # Reuse immutable model verification, WITHOUT rerunning the completed main evaluation.
    ref,all_models,_,_,_,_=verify(SimpleNamespace(**vars(args),phase='smoke'))
    all_cases,_=load_initial_cases(args.initial_states,50)
    selected=[]
    for archive_index,case in enumerate(all_cases):
        if case['case_id'] in CASES:
            assert all(case[k]==ref['cases'][archive_index][k] for k in ('case_id','state_sha256','model_xml_sha256','ep_meta_present'))
            selected.append(dict(**case,archive_index=archive_index))
    assert [c['case_id'] for c in selected]==list(CASES)
    plan=[dict(model=label,case_id=case['case_id'],archive_index=case['archive_index'],factor=factor)
          for label in LABELS for case in selected for factor in (1.,.8)]
    print(json.dumps(dict(status='preflight_passed',episodes=len(plan),cases=list(CASES),models=list(LABELS),
                          episode_seeds=[2001+c['archive_index'] for c in selected],purpose='Qualitative diagnosis; not additional performance evidence'),indent=2),flush=True)
    if args.check_only:return
    assert args.output_dir is not None and not args.output_dir.exists()
    args.output_dir.mkdir(parents=True)
    manifest=dict(status='running',phase='qualitative_diagnostic',started_utc=datetime.now(timezone.utc).isoformat(),
                  planned_episodes=12,completed_episodes=0,plan=plan,reference_sha256=sha256_file(args.reference),
                  script_sha256=sha256_file(__file__),rollout_core_sha256=sha256_file(Path(__file__).with_name('evaluate_brightness_repeats.py')),
                  training_manifest_sha256=ref['training_manifest_sha256'],initial_archive_sha256=ref['initial_archive_sha256'],
                  case_selection='First two archived cases where seed2 shuffled succeeded 3/3 at both factors and brightening/darkening failed 3/3; selected from existing results for illustration',
                  extra_render_calls=False,policy_ground_truth_object_input=False,
                  notes=['Diagnostics only; never replace or pool with previous 2700 rollouts',
                         'GIFs are 84x84 existing observations enlarged to 336; native NPZ retains every frame',
                         'Terminal frame is observed after final action; not used for another model action',
                         'Instrumentation and nondeterminism may change repeated outcomes; no equality stopping rule'])
    def save():(args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    save();env=None
    try:
        import numpy as np
        import torch
        import robosuite
        import robosuite.macros as macros
        import robomimic.utils.file_utils as FileUtils
        runtime=dict(torch=str(torch.__version__),numpy=np.__version__,robosuite=robosuite.__version__,gpu=torch.cuda.get_device_name(0),
                     image_convention=macros.IMAGE_CONVENTION,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                     cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,
                     matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
        assert runtime==ref['runtime'];manifest['runtime']=runtime
        policies={};first_meta=None
        for label in LABELS:
            model=all_models[label]
            policy,checkpoint=FileUtils.policy_from_checkpoint(ckpt_path=model['path'],device=torch.device('cuda:0'),verbose=False)
            config,_=FileUtils.config_from_checkpoint(ckpt_dict=checkpoint)
            assert int(config.train.seed)==2 and config.algo.rnn.enabled and not config.algo.rnn.open_loop
            assert list(config.observation.modalities.obs.low_dim)+list(config.observation.modalities.obs.rgb)==KEYS
            meta=metadata_snapshot(checkpoint)
            if env is None:
                first_meta=meta;env,_=FileUtils.env_from_checkpoint(ckpt_dict=checkpoint,render=False,render_offscreen=True,verbose=False)
            else:assert_matching_metadata(meta,first_meta)
            policies[label]=policy
        manifest['models']={label:all_models[label] for label in LABELS};save()
        by_id={c['case_id']:c for c in selected};references={};results=[]
        for number,item in enumerate(plan,1):
            case=by_id[item['case_id']];seed=2001+item['archive_index']
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            trace=Trace(env)
            with torch.inference_mode():
                result,snapshot,_=run_episode(policies[item['model']],env,case,KEYS,item['factor'],400,
                                              initial_reference=references.get(item['case_id']),observer=trace)
            references.setdefault(item['case_id'],snapshot)
            assert len(trace.rows)==result['steps']+1
            folder=args.output_dir/f'{number:02d}_{item["model"]}_{item["case_id"]}_factor{item["factor"]}'
            trace.save(folder)
            results.append(diagnostic_record(item,result,folder.name,trace.rows))
            (args.output_dir/'diagnostic_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
            manifest['completed_episodes']=number;save()
            print(f'[{number}/12] {item["model"]} {item["case_id"]} factor={item["factor"]} success={result["success"]}; trace={folder.name}',flush=True)
        (args.output_dir/'diagnostic_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        manifest.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat());save()
        archive=args.output_dir.with_suffix('.zip')
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(args.output_dir.rglob('*')):
                if p.is_file():z.write(p,Path(args.output_dir.name)/p.relative_to(args.output_dir))
        import shutil
        shutil.copyfile(archive,Path('outputs/order_diagnostic12_latest.zip'))
        Path('outputs/latest_order_diagnostic12.txt').write_text(str(args.output_dir)+'\n')
        print('ORDER_DIAGNOSTIC12_COMPLETED; ZIP: outputs/order_diagnostic12_latest.zip',flush=True)
    except BaseException as error:
        manifest.update(status='failed',error=f'{type(error).__name__}: {error}');save();raise
    finally:
        if env is not None:dispose_environment(env)


if __name__=='__main__':main()
