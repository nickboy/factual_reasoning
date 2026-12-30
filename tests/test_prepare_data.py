# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for scripts/prepare_data.py; local JSONL files stand in for the Hugging Face Hub."""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"
SPEC = importlib.util.spec_from_file_location("prepare_data", SCRIPT)
prepare_data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare_data)

STAGES = ("sft", "dpo", "grpo")


class PrepareDataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        hub = Path(tmp.name) / "hub"
        splits = {
            "sft": [{"prompt": f"p{i}", "response": f"r{i}"} for i in range(20)],
            "dpo": [
                {"prompt": f"p{i}", "chosen": f"c{i}", "rejected": f"x{i}", "question": f"q{i}"}
                for i in range(20)
            ],
        }
        for split, rows in splits.items():
            path = hub / split / "train.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        fake_hub = types.ModuleType("huggingface_hub")
        fake_hub.hf_hub_download = lambda repo_id, repo_type, filename: str(hub / filename)
        patcher = mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.data = Path(tmp.name) / "data"

    def run_main(self, *args):
        argv = ["prepare_data.py", "--output-dir", str(self.data), *args]
        with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
            prepare_data.main()

    def count_rows(self, stage, name):
        return len((self.data / stage / name).read_text(encoding="utf-8").splitlines())

    def test_writes_train_and_smoke_files(self):
        self.run_main("--max-examples", "15")
        for stage in STAGES:
            self.assertEqual(self.count_rows(stage, "train.jsonl"), 15)
            self.assertEqual(self.count_rows(stage, "smoke_train.jsonl"), 10)

    def test_smoke_only_keeps_existing_train_files(self):
        full_data = '{"src": "full data"}\n'
        for stage in STAGES:
            (self.data / stage).mkdir(parents=True)
            (self.data / stage / "train.jsonl").write_text(full_data, encoding="utf-8")
        # Partial smoke setup: only the SFT smoke file exists.
        (self.data / "sft" / "smoke_train.jsonl").write_text('{"src": "old"}\n', encoding="utf-8")

        self.run_main("--max-examples", "10", "--smoke-only")

        for stage in STAGES:
            train_file = self.data / stage / "train.jsonl"
            self.assertEqual(train_file.read_text(encoding="utf-8"), full_data)
            self.assertEqual(self.count_rows(stage, "smoke_train.jsonl"), 10)

    def test_smoke_only_does_not_create_train_files(self):
        self.run_main("--max-examples", "10", "--smoke-only")
        for stage in STAGES:
            self.assertFalse((self.data / stage / "train.jsonl").exists())
            self.assertEqual(self.count_rows(stage, "smoke_train.jsonl"), 10)


if __name__ == "__main__":
    unittest.main()
