import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from scripts.cache_latents import (
    model_identity, require_same_model, sha256_file, validate_manifest,
    validate_raw_episode, verify_existing_cache,
)
from scripts.train_adapter import ACTION_CONTROL_DEFINITIONS, evaluate, load_cache
from scripts.calibrate_alarm import residual_statistics, validate_adapter_identity, validate_quantile


def base_identity():
    return {"checkpoint_sha256": "a"*64, "encoder_sha256": "b"*64,
            "source_revision": "c"*40, "dino_revision": "d"*40,
            "frameskip": 5, "num_hist": 3, "image_size": 224}


class PipelineIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.raw_dir, self.cache_dir = self.root/"raw", self.root/"cache"
        self.raw_dir.mkdir(); self.cache_dir.mkdir()
        self.filename = "episode_000001.npz"
        frames = np.zeros((5, 32, 32, 3), dtype=np.uint8)
        positions = np.arange(20, dtype=np.float32).reshape(5,4)
        self.raw = {"rgb": frames[:-1], "next_rgb": frames[1:], "proprio": positions[:-1],
                    "next_proprio": positions[1:], "applied_action": np.ones((4,5,2),np.float32),
                    "exogenous_transition": np.zeros(4,dtype=bool), "seed":np.array(1),
                    "split":np.array("train"), "frameskip":np.array(5)}
        np.savez_compressed(self.raw_dir/self.filename, **self.raw)
        self.source = {"schema":"pusht_macro_transitions_v1", "complete":True, "split":"train",
                       "seeds":[1], "frameskip":5, "episodes":[{"seed":1,"file":self.filename,
                       "transitions":4,"sha256":sha256_file(self.raw_dir/self.filename)}]}
        (self.raw_dir/"manifest.json").write_text(json.dumps(self.source))
        self.encoded = {"visual":np.zeros((5,196,384),np.float16), "proprio":np.zeros((5,10),np.float16),
                        "actions":self.raw["applied_action"].copy(), "external":self.raw["exogenous_transition"].copy(),
                        "seed":np.array(1), "split":np.array("train")}
        np.savez_compressed(self.cache_dir/self.filename, **self.encoded)
        self.manifest = {"schema":"dino_observation_cache_v1", "complete":True, "split":"train", "seeds":[1],
                         "base":base_identity(), "source_manifest_sha256":sha256_file(self.raw_dir/"manifest.json"),
                         "episodes":[{"seed":1,"file":self.filename,"frames":5,
                                      "sha256":sha256_file(self.cache_dir/self.filename)}]}
        self.write_cache()

    def tearDown(self):
        self.tmp.cleanup()

    def write_cache(self):
        (self.cache_dir/"manifest.json").write_text(json.dumps(self.manifest))

    def rewrite_episode(self):
        np.savez_compressed(self.cache_dir/self.filename, **self.encoded)
        self.manifest["episodes"][0]["sha256"] = sha256_file(self.cache_dir/self.filename)
        self.write_cache()

    def test_valid_cache_and_external_window_exclusion(self):
        _, _, windows = load_cache(self.cache_dir,"train")
        self.assertEqual(windows,[(0,0),(0,1)])
        self.encoded["external"][0] = True
        self.rewrite_episode()
        self.assertEqual(load_cache(self.cache_dir,"train")[2],[(0,1)])

    def test_incomplete_missing_and_duplicated_seed_manifests_rejected(self):
        mutations = [lambda m:m.pop("complete"), lambda m:m.update(complete=False),
                     lambda m:m.update(seeds=[1,1]), lambda m:m.update(seeds=[1,2]),
                     lambda m:m["episodes"].append(copy.deepcopy(m["episodes"][0])),
                     lambda m:m["episodes"][0].update(seed=2),
                     lambda m:m["episodes"][0].update(file="../escape.npz")]
        for change in mutations:
            with self.subTest(change=change):
                manifest=copy.deepcopy(self.manifest); change(manifest)
                with self.assertRaises(ValueError):
                    validate_manifest(manifest,schema="dino_observation_cache_v1")

    def test_duplicate_filenames_rejected_even_with_unique_seeds(self):
        manifest=copy.deepcopy(self.manifest)
        manifest["seeds"].append(2)
        manifest["episodes"].append({**manifest["episodes"][0],"seed":2})
        with self.assertRaisesRegex(ValueError,"filenames"):
            validate_manifest(manifest,schema="dino_observation_cache_v1")

    def test_file_hash_and_payload_seed_checked_independently(self):
        with (self.cache_dir/self.filename).open("ab") as stream:stream.write(b"tamper")
        with self.assertRaisesRegex(ValueError,"hash mismatch"):load_cache(self.cache_dir,"train")
        self.encoded["seed"]=np.array(2)
        self.rewrite_episode()
        with self.assertRaisesRegex(ValueError,"payload seed"):load_cache(self.cache_dir,"train")

    def test_payload_split_shape_and_nonfinite_values_rejected(self):
        for change in (lambda d:d.update(split=np.array("test")),
                       lambda d:d.update(actions=np.zeros((4,4,2),np.float32)),
                       lambda d:d["visual"].__setitem__((0,0,0),np.nan)):
            original=copy.deepcopy(self.encoded)
            change(self.encoded);self.rewrite_episode()
            with self.assertRaises(ValueError):load_cache(self.cache_dir,"train")
            self.encoded=original

    def test_raw_temporal_discontinuity_is_detected(self):
        validate_raw_episode(self.raw,self.source["episodes"][0],self.source)
        self.raw["next_proprio"]=self.raw["next_proprio"].copy()
        self.raw["next_proprio"][0,0]+=1
        with self.assertRaisesRegex(ValueError,"discontinuity"):
            validate_raw_episode(self.raw,self.source["episodes"][0],self.source)

    def test_legacy_completion_requires_full_source_audit(self):
        del self.manifest["complete"];self.write_cache()
        with self.assertRaisesRegex(ValueError,"completion"):load_cache(self.cache_dir,"train")
        result=verify_existing_cache(self.raw_dir,self.cache_dir)
        self.assertTrue(result["complete"])
        self.assertFalse(result["completion_audit"]["reencoded"])
        self.assertEqual(len(load_cache(self.cache_dir,"train")[2]),2)

    def test_legacy_completion_cannot_hide_action_mismatch_or_explicit_failure(self):
        del self.manifest["complete"]
        self.encoded["actions"][0,0,0]=2;self.rewrite_episode()
        with self.assertRaisesRegex(ValueError,"actions/mask"):
            verify_existing_cache(self.raw_dir,self.cache_dir)
        self.manifest["complete"]=False;self.write_cache()
        with self.assertRaisesRegex(ValueError,"incomplete"):
            verify_existing_cache(self.raw_dir,self.cache_dir)

    def test_model_identity_includes_encoder_and_temporal_configuration(self):
        original=base_identity()
        require_same_model({**original,"device":"cpu"},{**original,"device":"mps"})
        for field,value in (("encoder_sha256","e"*64),("frameskip",4),("source_revision","f"*40)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,field):
                require_same_model(original,{**original,field:value})
        incomplete={k:v for k,v in original.items() if k!="encoder_sha256"}
        with self.assertRaisesRegex(ValueError,"encoder_sha256"):model_identity(incomplete)

    def test_no_action_control_is_physical_zero_not_dataset_mean(self):
        _,episodes,indices=load_cache(self.cache_dir,"train")
        wm=SimpleNamespace(device="cpu",model=SimpleNamespace(eval=lambda:None),
                           action_mean=torch.tensor([-.0087,.0068]))
        seen=[]
        def capture(wm,observed,target,actions):
            seen.append(actions.clone())
            return {"visual_mse":torch.zeros(len(actions))}
        with mock.patch("scripts.train_adapter.prediction_errors",side_effect=capture):
            evaluate(wm,episodes,indices,2,"no_action")
        self.assertTrue(torch.all(seen[0][:,:-1]==1))
        self.assertTrue(torch.all(seen[0][:,-1]==0))
        self.assertFalse(torch.all(seen[0][:,-1]==wm.action_mean))
        self.assertIn("mean-action",ACTION_CONTROL_DEFINITIONS["legacy_pilot_note"])

    def test_quantile_and_residual_integrity(self):
        summary=residual_statistics([0.,1.,2.,3.],.75,4)
        self.assertEqual(summary["visual_residual_threshold"],3.)
        self.assertEqual(summary["quantile_method"],"higher")
        for bad in (0.,1.,-.1,1.1,float("nan"),float("inf"),True):
            with self.subTest(quantile=bad),self.assertRaises(ValueError):validate_quantile(bad)
        for values,count in (([],0),([1.],2),([-1.],1),([float("nan")],1),([[1.]],1)):
            with self.subTest(values=values),self.assertRaises(ValueError):residual_statistics(values,.95,count)

    def test_calibration_adapter_identity_and_partition_disjointness(self):
        runtime=base_identity()
        metadata={"base_identity":runtime,"base_encoder_sha256":runtime["encoder_sha256"],
                  "base_checkpoint_sha256":runtime["checkpoint_sha256"],"train_seeds":[1],"validation_seeds":[100]}
        validate_adapter_identity(metadata,runtime,[200])
        for change in (lambda m:m.update(base_encoder_sha256="e"*64),
                       lambda m:m.update(train_seeds=[1,1]),
                       lambda m:m.update(validation_seeds=[1]),
                       lambda m:m.update(train_seeds=[200])):
            altered=copy.deepcopy(metadata);change(altered)
            with self.assertRaises(ValueError):validate_adapter_identity(altered,runtime,[200])


if __name__ == "__main__":
    unittest.main()
