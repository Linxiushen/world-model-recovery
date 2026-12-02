import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.freeze_v2 import create_freeze_v2
from wm_recovery.provenance import UPSTREAM_SOURCE_FILES, freeze_binding, sha256
from wm_recovery.provenance_v2 import (
    EVALUATION_KEYS, FINAL_SEEDS_V2, validate_freeze_v2,
    verify_frozen_generation_v2, verify_frozen_run_v2, verify_frozen_runtime_v2,
)


class V2FreezeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ("wm_recovery/planning.py", "scripts/evaluate_control.py", "integrations/dino_wm/attention.py", "pyproject.toml", "uv.lock"):
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("# test source\n")
        for name in UPSTREAM_SOURCE_FILES:
            p = self.root / ".cache/dino_wm" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("# upstream fixture\n")
        self.identity = dict(checkpoint_sha256="a"*64, encoder_sha256="b"*64,
                             source_revision="c"*40, dino_revision="d"*40,
                             frameskip=5, num_hist=3, image_size=224)
        self.runtime = {**self.identity, "attention_backend": "sdpa",
            "attention_implementation_sha256": sha256(self.root / "integrations/dino_wm/attention.py"),
            "source_files_sha256": {n: sha256(self.root / ".cache/dino_wm" / n) for n in UPSTREAM_SOURCE_FILES}}
        self.metadata = {"base_identity": self.identity, "base_checkpoint_sha256": "a"*64,
            "base_encoder_sha256": "b"*64, "model_seed": 0, "selected_epoch": 10,
            "train_seeds": [0, 1], "validation_seeds": [100, 101],
            "train_cache_manifest_sha256": "1"*64, "validation_cache_manifest_sha256": "2"*64,
            "attention_backend": "sdpa", "adapted_layers": ["transformer.layer"]}
        self.adapter = self.root / "adapter.json"
        self.adapter.write_text(json.dumps({"metadata": self.metadata}))
        task_dir = self.root / "artifacts/tasks-development"
        task_dir.mkdir(parents=True)
        task_path = task_dir / "manifest.json"
        task_path.write_text(json.dumps({"complete": True, "split": "development", "seeds": [300, 301]}))
        self.evaluation = dict(horizon=75, planning_horizon=2, candidates=16, iterations=2,
            batch_size=8, proprio_weight=.2, proprio_objective="embedding", goal_patch_weight=0.,
            goal_patch_count=32, predictor_precision="fp16", conditions=["clean"],
            disturbance_step=0, shift_pixels=35., camera_pixels=4.)
        self.configs = {}
        for name, adapted in [("pretrained", False), ("rollout", True)]:
            args = {**self.evaluation, "tasks": "artifacts/tasks-development", "seeds": "",
                "policy": "adapted_mpc" if adapted else "frozen_mpc", "model_seed": 0 if adapted else None,
                "adapter": "adapter.json" if adapted else None, "calibration": None}
            folder = self.root / "artifacts" / name
            folder.mkdir()
            config = {"args": args, "complete": True, "episodes_expected": 2,
                "base": self.runtime, "task_manifest_sha256": sha256(task_path),
                "adaptation": self.metadata if adapted else None, "adapter_sha256": sha256(self.adapter) if adapted else None,
                "threshold": None, "adapter_merged_for_inference": adapted,
                "merged_lora_layers": self.metadata["adapted_layers"] if adapted else []}
            path = folder / "config.json"
            path.write_text(json.dumps(config))
            rows = [dict(seed=seed, condition="clean", split="development", policy=args["policy"], model_seed=args["model_seed"]) for seed in [300,301]]
            (folder / "episodes.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            self.configs[name] = path
        self.frozen = self.create()
        self.path = self.root / "freeze.json"
        self.path.write_text(json.dumps(self.frozen))
        self.manifest = {"split": "final_v2", "seeds": FINAL_SEEDS_V2,
                         "freeze_manifest": freeze_binding(self.path, self.root)}

    def create(self):
        return create_freeze_v2(self.configs, self.root,
            metadata_loader=lambda path: json.loads(path.read_text())["metadata"])

    def args(self, name="pretrained", **extra):
        variant = self.frozen["variants"][name]
        args = {**variant["evaluation"], "experiment_variant": name, "policy": variant["policy"],
            "model_seed": variant["model_seed"], "adapter": self.adapter if variant["adapter"] else None,
            "calibration": None, "seeds": ""}
        args.update(extra)
        return SimpleNamespace(**args)

    def test_complete_panel_variants_generation_runtime_bind_to_same_digest(self):
        digest = sha256(self.path)
        self.assertEqual(verify_frozen_generation_v2(self.path, FINAL_SEEDS_V2, self.root, size=224), digest)
        for name in self.configs:
            self.assertEqual(verify_frozen_run_v2(self.manifest, self.args(name), self.root), digest)
        self.assertEqual(verify_frozen_runtime_v2(self.manifest, self.runtime, self.root), digest)
        self.assertEqual(self.frozen["variants"]["pretrained"]["evaluation"]["conditions"], ["clean", "block_shift", "camera_shift"])

    def test_partial_panel_generation_and_execution_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "seeds/size"):
            verify_frozen_generation_v2(self.path, FINAL_SEEDS_V2[:2], self.root, size=224)
        with self.assertRaisesRegex(ValueError, "complete final seed panel"):
            verify_frozen_run_v2(self.manifest, self.args(seeds="20000,20001"), self.root)
        altered = dict(self.manifest, seeds=FINAL_SEEDS_V2[:2])
        with self.assertRaisesRegex(ValueError, "complete final panel"):
            verify_frozen_run_v2(altered, self.args(), self.root)

    def test_missing_or_changed_freeze_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            verify_frozen_run_v2({"split": "final_v2"}, self.args(), self.root)
        self.path.write_text(self.path.read_text()+"\n")
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            verify_frozen_run_v2(self.manifest, self.args(), self.root)

    def test_source_change_or_inventory_change_blocks_generation(self):
        source = self.root / "wm_recovery/planning.py"
        original = source.read_text()
        source.write_text("# changed\n")
        with self.assertRaisesRegex(ValueError, "source changed"):
            verify_frozen_generation_v2(self.path, FINAL_SEEDS_V2, self.root, size=224)
        source.write_text(original)
        (self.root / "scripts/new.py").write_text("# new\n")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            verify_frozen_run_v2(self.manifest, self.args(), self.root)

    def test_adapter_change_blocks_panel_access(self):
        self.adapter.write_text(self.adapter.read_text()+"\n")
        with self.assertRaisesRegex(ValueError, "adapter artifact changed"):
            verify_frozen_generation_v2(self.path, FINAL_SEEDS_V2, self.root, size=224)
        with self.assertRaisesRegex(ValueError, "adapter artifact changed"):
            verify_frozen_run_v2(self.manifest, self.args("rollout"), self.root)

    def test_config_variant_model_seed_and_adapter_substitution_are_rejected(self):
        for field, value in [("candidates",24), ("proprio_objective","position"), ("conditions",["clean"]), ("horizon",80)]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "option differs"):
                verify_frozen_run_v2(self.manifest, self.args(**{field:value}), self.root)
        with self.assertRaisesRegex(ValueError, "not declared"):
            verify_frozen_run_v2(self.manifest, self.args(experiment_variant="new"), self.root)
        with self.assertRaisesRegex(ValueError, "training seed differs"):
            verify_frozen_run_v2(self.manifest, self.args("rollout", model_seed=1), self.root)
        wrong = self.root / "wrong.pt"
        wrong.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "adapter differs"):
            verify_frozen_run_v2(self.manifest, self.args("rollout", adapter=wrong), self.root)

    def test_runtime_identity_and_upstream_drift_are_rejected(self):
        for key, value, message in [("encoder_sha256","0"*64,"model/encoder"),
                                   ("attention_backend","upstream","attention execution"),
                                   ("source_files_sha256",{},"upstream implementation")]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                verify_frozen_runtime_v2(self.manifest, dict(self.runtime, **{key:value}), self.root)

    def test_final_partition_cannot_be_refrozen_after_access(self):
        path = self.root / "artifacts/opened/manifest.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"split":"final_v2","complete":False}))
        with self.assertRaisesRegex(ValueError, "already accessed"):
            self.create()

    def test_incomplete_or_duplicate_development_evidence_is_rejected(self):
        p = self.configs["pretrained"]
        d = json.loads(p.read_text()); d["complete"] = False; p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.create()
        d["complete"] = True; p.write_text(json.dumps(d))
        episodes = p.parent / "episodes.jsonl"
        first = episodes.read_text().splitlines()[0]
        episodes.write_text(first+"\n"+first+"\n")
        with self.assertRaisesRegex(ValueError, "episode records"):
            self.create()

    def test_metadata_leakage_and_malformed_variants_are_rejected(self):
        bad = copy.deepcopy(self.frozen)
        bad["variants"]["rollout"]["adaptation"]["train_seeds"] = [20000]
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_freeze_v2(bad)
        bad = copy.deepcopy(self.frozen)
        bad["variants"]["pretrained"]["evaluation"].pop("proprio_objective")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_freeze_v2(bad)


if __name__ == "__main__":
    unittest.main()
