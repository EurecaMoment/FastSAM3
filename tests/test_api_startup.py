"""Startup regression checks; no model weights, CUDA, or training tools required."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from sam3.api import cli, config


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="fastsam3 startup ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "checkpoints").mkdir()
        (self.root / "checkpoints" / "sam3.pt").write_bytes(b"test checkpoint")
        self.env_file = self.root / ".env"
        self.env_file.write_text(
            "SAM3_PORT=8123\nSAM3_BATCH_SIZE=8\nCUDA_VISIBLE_DEVICES=2\n"
        )
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.project = patch.object(config, "PROJECT_ROOT", self.root)
        self.project.start()
        self.addCleanup(self.project.stop)

    def test_help_needs_neither_cuda_nor_checkpoint(self):
        (self.root / "checkpoints" / "sam3.pt").unlink()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(SystemExit) as result:
                cli.main(["--help"])
        self.assertEqual(result.exception.code, 0)
        self.assertIn("--gpu", output.getvalue())

    def test_package_and_cli_import_without_model_or_torch(self):
        source_root = str(Path(__file__).resolve().parents[1])
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sam3.api.cli, sys; assert 'torch' not in sys.modules; assert 'submitit' not in sys.modules",
            ],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": source_root},
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_configuration_precedence_before_runtime_initialization(self):
        os.environ["SAM3_PORT"] = "8222"
        snapshots = []

        def runtime_check():
            snapshots.append(dict(os.environ))
            return {"ready_to_start": True}

        server = types.SimpleNamespace(
            run=lambda *args, **kwargs: snapshots.append(kwargs)
        )
        with patch.object(cli, "check_runtime", runtime_check), patch.dict(
            sys.modules, {"uvicorn": server}
        ):
            cli.main(
                [
                    "--gpu",
                    "0",
                    "--port",
                    "8333",
                    "--max-batch-size",
                    "4",
                    "--max-gpu-memory-gb",
                    "18",
                ]
            )
        self.assertEqual(snapshots[0]["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(snapshots[0]["SAM3_PORT"], "8333")
        self.assertEqual(snapshots[0]["SAM3_BATCH_SIZE"], "4")
        self.assertEqual(snapshots[0]["SAM3_MAX_GPU_MEMORY_GB"], "18.0")
        self.assertEqual(snapshots[1]["port"], 8333)
        self.assertEqual(snapshots[1]["workers"], 1)

    def test_exported_environment_overrides_dotenv(self):
        os.environ["SAM3_PORT"] = "8222"
        cli.configure([])
        self.assertEqual(os.environ["SAM3_PORT"], "8222")
        self.assertEqual(os.environ["SAM3_BATCH_SIZE"], "8")

    def test_paths_are_independent_of_working_directory(self):
        self.env_file.write_text(
            "SAM3_CHECKPOINT=checkpoints/sam3.pt\nSAM3_VIDEO_DIR=var/video_sessions\n"
        )
        with contextlib.chdir(self.root.parent):
            cli.configure([])
        self.assertEqual(config.get_checkpoint(), self.root / "checkpoints" / "sam3.pt")
        self.assertEqual(config.get_video_dir(), self.root / "var" / "video_sessions")

    def test_explicit_env_file_is_used_and_secrets_remain_literal(self):
        alternate = self.root / "separate config.env"
        secret = "literal-$(do-not-execute)-`data`"
        alternate.write_text(f"SAM3_PORT=8444\nSAM3_API_KEY='{secret}'\n")
        cli.configure(["--env-file", str(alternate)])
        self.assertEqual(os.environ["SAM3_PORT"], "8444")
        self.assertEqual(os.environ["SAM3_API_KEY"], secret)
        self.assertNotIn("SAM3_BATCH_SIZE", os.environ)

    def test_missing_checkpoint_fails_before_runtime_import(self):
        with patch.object(cli, "check_runtime") as runtime:
            with contextlib.redirect_stderr(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as result:
                    cli.main(["--model", str(self.root / "missing.pt")])
        self.assertEqual(result.exception.code, 2)
        self.assertIn("Checkpoint not found", output.getvalue())
        runtime.assert_not_called()

    def test_invalid_environment_settings_are_rejected_without_secret_leak(self):
        for name, value in (
            ("SAM3_PORT", "70000"),
            ("SAM3_BATCH_SIZE", "0"),
            ("SAM3_GRAPH_BUCKETS", "0,4"),
            ("SAM3_GPU_MEMORY_FRACTION", "nan"),
            ("SAM3_GPU_MEMORY_FRACTION", "0"),
            ("SAM3_MAX_GPU_MEMORY_GB", "80"),
        ):
            with self.subTest(name=name), patch.dict(
                os.environ, {name: value, "SAM3_API_KEY": "private-key"}
            ):
                with contextlib.redirect_stderr(io.StringIO()) as output:
                    with self.assertRaises(SystemExit):
                        cli.configure([])
                self.assertNotIn("private-key", output.getvalue())

    def test_check_exits_without_launching_server(self):
        with patch.object(cli, "check_runtime", return_value={"ready_to_start": True}):
            with patch.dict(sys.modules, {"uvicorn": None}):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    cli.main(["--check"])
        self.assertIn('"ready_to_start": true', output.getvalue())


if __name__ == "__main__":
    unittest.main()
