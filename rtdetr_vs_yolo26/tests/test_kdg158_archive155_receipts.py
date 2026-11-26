"""Exercise C155 against the two published receipt identities and their real schemas."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import kdg158_replay as replay


class PublishedReceiptTests(unittest.TestCase):
    def test_real_155_receipts_are_bound_to_independent_server_files(self):
        command = replay.receipt_command(replay.read(replay.ARCHIVE155 / "native_commands.json"), "ptq-replay")
        wrapper, raw = replay.replay155_bindings(replay.ARCHIVE155, replay.ARCHIVE158, command)
        self.assertEqual(command["returncode"], 1)
        self.assertEqual(wrapper, {
            "path": "/home/seu/Desktop/detr/.code_sync/issue155_20261123_v1/replay_receipt.json",
            "sha256": "d67753084c04dfe95b11e6f5d4f87493352fd44dd11a6aea756396f8808318c7", "bytes": 1821})
        self.assertEqual(raw, {
            "path": "/home/seu/Desktop/detr/outputs/rtdetr_vs_yolo26/"
                    "kdg18_ptq_parallel_issue155_t1cq7jpz/replay_s43/replay.json",
            "sha256": "ec3517768a35881b37a164b93487db3f7dbfb8590f3ac40fdfb04928a776dd01", "bytes": 87493})
        archived = (replay.ARCHIVE155 / replay.RAW155_ARCHIVED).read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(archived).hexdigest(), raw["sha256"])
        receipt = json.loads(archived)
        self.assertIs(receipt["passed"], False)
        self.assertEqual(len(receipt["images"]), 60)
        self.assertEqual(sum(r["checks"]["fp32"]["passed"] for r in receipt["images"]), 0)

    def test_original_wrapper_command_and_raw_verdict_must_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "archive"
            archived = archive / replay.RAW155_ARCHIVED
            archived.parent.mkdir(parents=True)

            def bind(name, document):
                path = root / name
                data = json.dumps(document).encode()
                path.write_bytes(data)
                return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

            argv = ["bash", "run.sh", "ptq-replay", "--output", "/original/replay_s43"]
            command = {"name": "replay", "argv": argv, "returncode": 1}
            execution = {**command, "command": ["taskset", "-c", "0", *argv], "owned_group_empty": True}
            raw = bind("replay.json", {"passed": False})
            archived.write_bytes(Path(raw["path"]).read_bytes())
            for change in ({"returncode": 0}, {"argv": ["ptq-replay"]}, {"command": ["bash", "other"]}):
                with self.subTest(change=change):
                    wrapper = bind("replay_receipt.json", {**execution, **change})
                    with self.assertRaisesRegex(ValueError, "native command"):
                        replay.read_replay155(archive, command, wrapper, raw)
            wrapper = bind("replay_receipt.json", execution)
            raw = bind("replay.json", {"passed": True})
            with self.assertRaisesRegex(ValueError, "committed"):
                replay.read_replay155(archive, command, wrapper, raw)
            archived.write_bytes(Path(raw["path"]).read_bytes())
            with self.assertRaisesRegex(ValueError, "verdict"):
                replay.read_replay155(archive, command, wrapper, raw)


if __name__ == "__main__":
    unittest.main()
