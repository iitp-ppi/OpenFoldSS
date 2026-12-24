"""Integration contracts of the installed inference API."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from openfoldss import run_inference


class OutputTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.asset = self.root / "test-input"
        self.asset.touch()

    def run_example(self):
        return run_inference(self.asset, stereo_chemical_props=self.asset, output_dir=self.root)

    @patch.dict(os.environ)
    @patch("openfoldss.inference.subprocess.run")
    def test_default_assets_are_packaged_files(self, worker):
        os.environ.pop("OPENFOLDSS_STEREO_CHEMICAL_PROPS", None)
        worker.side_effect = subprocess.CalledProcessError(1, ["worker"])
        with self.assertRaises(subprocess.CalledProcessError):
            run_inference(output_dir=self.root)
        import openfoldss
        assets = Path(openfoldss.__file__).resolve().parent / "assets"
        options = worker.call_args.kwargs
        checkpoint = Path(json.loads(options["input"])["checkpoint"])
        self.assertEqual(checkpoint, assets / "finetuning_no_templ_2.pt")
        self.assertEqual(checkpoint.stat().st_size, 373226022)
        self.assertEqual(Path(options["env"]["OPENFOLDSS_STEREO_CHEMICAL_PROPS"]),
                         assets / "stereo_chemical_props.txt")

    @patch("openfoldss.inference.subprocess.run")
    def test_publish_only_the_completed_pair(self, worker):
        def write_results(command, *, cwd, **options):
            job = Path(cwd)
            for mode, name in (("baseline", "7w8e_A_relaxed.pdb"),
                               ("optimization", "optimized_relaxed.pdb")):
                (job / mode).mkdir()
                (job / mode / name).write_text(mode)
                (job / mode / "timings.json").write_text("{}")

        worker.side_effect = write_results
        baseline, profile = self.run_example()
        self.assertEqual((baseline.name, profile.name),
                         ("7w8e_A_openfold_relaxed.pdb", "7w8e_A_openfoldSS_relaxed.pdb"))
        self.assertEqual(sorted(baseline.parent.iterdir()), sorted((baseline, profile)))
        self.assertEqual([baseline.read_text(), profile.read_text()], ["baseline", "optimization"])
        with self.assertRaises(FileExistsError):
            self.run_example()
        self.assertEqual(worker.call_count, 1)

    @patch("openfoldss.inference.subprocess.run")
    def test_worker_failure_leaves_no_target(self, worker):
        worker.side_effect = subprocess.CalledProcessError(1, ["worker"])
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_example()
        self.assertFalse((self.root / "7w8e_A").exists())

    @patch("openfoldss.inference.subprocess.run")
    def test_missing_pair_leaves_no_target(self, worker):
        with self.assertRaisesRegex(RuntimeError, "Missing relaxed PDB"):
            self.run_example()
        self.assertEqual(set(self.root.iterdir()), {self.asset})
