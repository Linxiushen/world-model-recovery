"""CPU-only amendment checks; synthetic files, no environment or model execution."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('evaluable_runner',Path(__file__).with_name('run_evaluable_panel.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class AmendmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.tasks=self.root/'tasks';self.tasks.mkdir()
        self.sources={name:'a'*64 for name in m.GENERATION_SOURCES}
        self.frozen={'base_identity':{'image_size':224},'source_hashes':self.sources}
        entries=[]
        for seed in m.FINAL_SEEDS_V2:
            if seed==20021:
                entries.append({'seed':seed,'status':'failed','candidates':[{'rejection':'no_early_contact'},{'rejection':'insufficient_object_motion'}],
                    'candidates_examined':2,'rejected_candidates':2,'rejected':{'no_early_contact':1,'insufficient_object_motion':1}})
            else:
                path=self.tasks/f'task_{seed:06d}.npz';path.write_bytes(str(seed).encode())
                entries.append({'seed':seed,'status':'verified','file':path.name,'sha256':m.sha256(path),
                    'exact_prefix_replay':True,'exact_reference_replay':True,'reference_goal_success':True})
        self.manifest={'split':'final_v2','complete':False,'seeds':m.FINAL_SEEDS_V2,'failed_seeds':[20021],
            'size':224,'selection_uses_model_predictions':False,'source_hashes':self.sources,'tasks':entries}
        self.eligible=[s for s in m.FINAL_SEEDS_V2 if s!=20021]
        (self.tasks/'manifest.json').write_text(json.dumps(self.manifest))

    def test_all_verified_tasks_retained_and_missingness_separate(self):
        eligible,failed=m.validate_generation(self.manifest,self.tasks,self.frozen)
        self.assertEqual(eligible,self.eligible);self.assertEqual(len(eligible),29);self.assertEqual(failed,[20021])
        self.assertEqual(len(self.manifest['seeds']),30);self.assertFalse(self.manifest['complete'])

    def test_verified_task_mutation_or_inventory_addition_is_rejected(self):
        path=self.tasks/'task_020000.npz';path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed'):m.validate_generation(self.manifest,self.tasks,self.frozen)
        path.write_bytes(b'20000');(self.tasks/'task_099999.npz').write_bytes(b'extra')
        with self.assertRaisesRegex(ValueError,'inventory'):m.validate_generation(self.manifest,self.tasks,self.frozen)

    def test_missing_seed_cannot_be_replaced_hidden_or_forged(self):
        bad=copy.deepcopy(self.manifest);bad['tasks']=[r for r in bad['tasks'] if r['seed']!=20021]
        with self.assertRaisesRegex(ValueError,'exactly one'):m.validate_generation(bad,self.tasks,self.frozen)
        bad=copy.deepcopy(self.manifest);bad['failed_seeds']=[]
        with self.assertRaisesRegex(ValueError,'only generation failure'):m.validate_generation(bad,self.tasks,self.frozen)
        (self.tasks/'task_020021.npz').write_bytes(b'replacement')
        with self.assertRaisesRegex(ValueError,'no NPZ'):m.validate_generation(self.manifest,self.tasks,self.frozen)

    def test_incomplete_rejection_log_and_missing_success_verification_rejected(self):
        bad=copy.deepcopy(self.manifest);bad['tasks'][21]['candidates'].pop()
        with self.assertRaisesRegex(ValueError,'complete rejection log'):m.validate_generation(bad,self.tasks,self.frozen)
        bad=copy.deepcopy(self.manifest);bad['tasks'][0]['exact_reference_replay']=False
        with self.assertRaisesRegex(ValueError,'reference verification'):m.validate_generation(bad,self.tasks,self.frozen)

    def test_forecast_statistics_use_all29_paired_tasks_and_correct_sign(self):
        rows=[{'seed':s,'metrics':{'v1':{k:2. for k in m.METRICS},'motion':{k:1. for k in m.METRICS}}} for s in self.eligible]
        summary=m.forecast_summary(rows,['v1','motion'],self.eligible,{'bootstrap_seed':1,'bootstrap_draws':100})
        self.assertEqual(summary['n_tasks'],29);self.assertEqual(summary['assigned_tasks'],30)
        self.assertEqual(summary['paired_differences'][0]['metrics']['total_loss']['mean'],1.)
        self.assertEqual(summary['paired_differences'][0]['metrics']['total_loss']['nominal_95ci'],[1.,1.])
        with self.assertRaisesRegex(ValueError,'all common eligible'):m.forecast_summary(rows[:-1],['v1','motion'],self.eligible,{'bootstrap_seed':1,'bootstrap_draws':100})

    def test_control_matrix_87_rows_per_model_and_original_split_preserved(self):
        a={'eligible_seeds':self.eligible};v={'policy':'adapted_mpc','model_seed':0,'evaluation':{'conditions':['clean','block_shift','camera_shift'],'horizon':75}}
        rows=[dict(seed=s,condition=c,split=m.SPLIT,original_split='final_v2',success=False,policy='adapted_mpc',model_seed=0,
            success_metric='dino_pose_goal',steps=75,final_position_error=30.,final_angle_error=.4,planning_time_s=1.)
            for s in self.eligible for c in v['evaluation']['conditions']]
        m.audit_control_rows(rows,a,v);self.assertEqual(len(rows),87)
        with self.assertRaisesRegex(ValueError,'exactly all29'):m.audit_control_rows(rows[:-1],a,v)
        rows[0]['split']='final_v2'
        with self.assertRaisesRegex(ValueError,'identity'):m.audit_control_rows(rows,a,v)

    def test_prepare_rejects_existing_model_outputs_and_overwrite(self):
        dest=self.root/'amended/amendment.json';dest.parent.mkdir()
        (dest.parent/'forecasts.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'before any'):m.create_amendment(self.root/'freeze',self.tasks,dest,root=self.root)
        dest.write_text('{}')
        with self.assertRaises(FileExistsError):m.create_amendment(self.root/'freeze',self.tasks,dest,root=self.root)

    def test_prepare_pins_runner_and_preserves_original_files(self):
        freeze=self.root/'freeze.json';freeze.write_text('{}')
        before=m.sha256(self.tasks/'manifest.json')
        frozen={**self.frozen,'variants':{'v1':{},'motion':{}},'auxiliary_prediction_evaluation':{'split':'final_v2','task_count':30}}
        dest=self.root/'amended/amendment.json'
        with patch.object(m,'checked_inputs',return_value=(frozen,self.manifest,self.eligible,[20021])):
            a=m.create_amendment(freeze,self.tasks,dest,root=self.root)
        self.assertEqual(a['runner_sha256'],m.sha256(m.__file__))
        self.assertEqual(a['eligible_seeds'],self.eligible);self.assertEqual(a['assigned_count'],30)
        self.assertEqual(a['evaluated_count'],29);self.assertEqual(a['generation_failed'],[20021])
        self.assertEqual(a['original_generation_manifest_sha256'],before)
        self.assertEqual(m.sha256(self.tasks/'manifest.json'),before)
        self.assertEqual(a['prediction_protocol']['split'],m.SPLIT)

    def test_load_model_accepts_upstream_eval_returning_none(self):
        # The pinned upstream override mutates state but returns None, unlike
        # torch.nn.Module.eval(). No model weights or GPU are involved here.
        import torch
        calls=[]
        weight=torch.tensor([1.],dtype=torch.float32,requires_grad=True)
        class UpstreamStyleModel:
            def eval(self):
                calls.append('eval')
                return None
            def requires_grad_(self, enabled):
                calls.append(('requires_grad',enabled));weight.requires_grad_(enabled)
                return self
            def float(self):
                calls.append('float')
                return self
            def parameters(self):
                return [weight]
        wm=SimpleNamespace(model=UpstreamStyleModel(),metadata={'mock':'cpu'})
        with patch('integrations.dino_wm.DinoWM',return_value=wm) as factory, patch.object(m,'check_runtime') as checked:
            actual,metadata,layers=m.load_model({'attention_backend':'sdpa'},{'adapter':None},'cpu',self.root,fp32=True)
        self.assertIs(actual,wm);self.assertIsNone(metadata);self.assertEqual(layers,[])
        self.assertEqual(calls,['eval',('requires_grad',False),'float'])
        self.assertFalse(weight.requires_grad)
        factory.assert_called_once_with(device='cpu',attention_backend='sdpa')
        checked.assert_called_once_with(wm.metadata,{'attention_backend':'sdpa'})

    def test_runner_tampering_and_bad_amendment_identity_are_rejected_before_model_load(self):
        p=self.root/'bad.json';p.write_text(json.dumps({'schema':'world_model_control_v2_generation_missingness_amendment_v1','complete':True,
            'split':m.SPLIT,'pre_model_outputs_absent':True,'runner_sha256':'0'*64,'original_freeze_sha256':m.ORIGINAL_FREEZE_SHA256}))
        with self.assertRaisesRegex(ValueError,'pinned runner changed'):m.verify_amendment(p,root=self.root)


if __name__=='__main__':unittest.main()
