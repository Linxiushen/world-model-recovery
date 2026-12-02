import contextlib
import copy
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from scripts.run_v2_matrix import build_command, run_matrix, validate_completed
from wm_recovery.provenance_v2 import EVALUATION_KEYS


class V2RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.output = self.root / "results"
        self.tasks = self.root / "tasks"
        evaluation = dict(horizon=75, planning_horizon=2, candidates=16, iterations=2,
            batch_size=8, proprio_weight=.2, proprio_objective="embedding", goal_patch_weight=0.,
            goal_patch_count=32, predictor_precision="fp16", conditions=["clean","block_shift","camera_shift"],
            disturbance_step=0, shift_pixels=35., camera_pixels=4.)
        base = dict(policy="frozen_mpc", model_seed=None, adapter=None, evaluation=evaluation)
        adapted = copy.deepcopy(base)
        adapted.update(policy="adapted_mpc", model_seed=0, adapter="models/rollout/adapter.pt")
        adapted["evaluation"]["proprio_objective"] = "position"
        self.frozen = {"variants":{"pretrained":base, "rollout":adapted}}
        self.validator = Mock(return_value=(self.frozen, {}, "f"*64, "e"*64))
        self.calls = []

    def loader(self, directory, *, root):
        directory = Path(directory)
        if not (directory / "complete.json").is_file():
            raise ValueError("incomplete mock output")
        return ({"freeze_sha256":"f"*64, "task_manifest_sha256":"e"*64,
                 "args":{"experiment_variant":directory.name}},
                {("clean",20000):{"split":"final_v2"}})

    def runner(self, command, **kwargs):
        # Synchronous function completes one output before the next call starts.
        for previous in self.calls:
            self.assertTrue((previous / "complete.json").is_file())
        out = Path(command[command.index("--out")+1])
        out.mkdir()
        (out / "complete.json").write_text("{}")
        kwargs["stdout"].write("stdout evidence\n")
        kwargs["stderr"].write("stderr evidence\n")
        self.assertTrue(kwargs["check"])
        self.calls.append(out)

    def matrix(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_matrix("unused-freeze.json", self.tasks, self.output, root=self.root,
                              validator=self.validator, loader=self.loader, runner=self.runner, **kwargs)

    def test_command_contains_every_frozen_option_and_adapter_identity(self):
        for name in self.frozen["variants"]:
            command = build_command(name, self.output/name, self.tasks, self.frozen, self.root, "20000,20001,20002")
            self.assertEqual(command[command.index("--experiment-variant")+1], name)
            for key in EVALUATION_KEYS:
                self.assertIn("--"+key.replace("_","-"), command)
            if name == "rollout":
                self.assertEqual(command[command.index("--adapter")+1], str(self.root/"models/rollout/adapter.pt"))
                self.assertEqual(command[command.index("--model-seed")+1], "0")
                self.assertEqual(command[command.index("--proprio-objective")+1], "position")
            else:
                self.assertNotIn("--adapter", command)
                self.assertNotIn("--model-seed", command)

    def test_variants_run_serially_with_separate_nonoverwritten_logs(self):
        records = self.matrix()
        self.assertEqual([r["variant"] for r in records], ["pretrained","rollout"])
        self.assertTrue(all(r["status"] == "completed" for r in records))
        for name in self.frozen["variants"]:
            self.assertEqual((self.output/(name+".stdout.log")).read_text(), "stdout evidence\n")
            self.assertEqual((self.output/(name+".stderr.log")).read_text(), "stderr evidence\n")
        with self.assertRaises(FileExistsError):
            self.matrix()

    def test_resume_audits_then_skips_complete_outputs(self):
        self.matrix()
        count = len(self.calls)
        records = self.matrix(resume=True)
        self.assertEqual(len(self.calls), count)
        self.assertTrue(all(r["status"] == "reused" for r in records))

    def test_incomplete_later_variant_blocks_all_new_work_and_is_preserved(self):
        incomplete = self.output / "rollout"
        incomplete.mkdir(parents=True)
        marker = incomplete / "partial.json"
        marker.write_text("original")
        with self.assertRaisesRegex(ValueError, "incomplete or invalid"):
            self.matrix(resume=True)
        self.assertEqual(self.calls, [])
        self.assertEqual(marker.read_text(), "original")
        self.assertFalse((self.output/"pretrained").exists())

    def test_resume_rejects_other_freeze_or_variant(self):
        loaded = self.loader
        def wrong(directory, *, root):
            config, rows = loaded(directory, root=root)
            config["freeze_sha256"] = "0"*64
            return config, rows
        self.matrix()
        with self.assertRaisesRegex(ValueError, "another freeze"):
            validate_completed(self.output/"pretrained", "pretrained", "f"*64,"e"*64,self.root,loader=wrong)
        with self.assertRaisesRegex(ValueError, "another freeze.*variant"):
            validate_completed(self.output/"pretrained", "rollout", "f"*64,"e"*64,self.root,loader=self.loader)

    def test_failed_process_retains_partial_output_and_both_logs(self):
        def failure(command, **kwargs):
            out = Path(command[command.index("--out")+1]); out.mkdir()
            (out/"partial.json").write_text("keep")
            kwargs["stderr"].write("failure evidence\n")
            raise subprocess.CalledProcessError(1, command)
        with self.assertRaises(subprocess.CalledProcessError), contextlib.redirect_stdout(io.StringIO()):
            run_matrix("unused",self.tasks,self.output,root=self.root,validator=self.validator,
                       loader=self.loader,runner=failure)
        self.assertEqual((self.output/"pretrained/partial.json").read_text(), "keep")
        self.assertEqual((self.output/"pretrained.stderr.log").read_text(), "failure evidence\n")
        self.assertTrue((self.output/"pretrained.stdout.log").is_file())
        self.assertFalse((self.output/"rollout").exists())

    def test_orphan_logs_and_invalid_capture_seeds_block_execution(self):
        with self.assertRaisesRegex(ValueError, "capture seeds"):
            self.matrix(capture_seeds="300")
        self.output.mkdir()
        log = self.output/"pretrained.stdout.log"; log.write_text("old evidence")
        with self.assertRaisesRegex(FileExistsError, "previous attempt logs"):
            self.matrix(resume=True)
        self.assertEqual(log.read_text(), "old evidence")
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
