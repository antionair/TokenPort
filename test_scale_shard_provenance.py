import csv
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

# Keep the test independent of optional Hugging Face packages.
SCRIPT = Path(__file__).with_name("prepare_scale_shard.py")
SPEC = importlib.util.spec_from_file_location("prepare_scale_shard", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
with patch.dict(sys.modules, {
    "datasets": types.SimpleNamespace(load_dataset=lambda *args, **kwargs: None),
    "transformers": types.SimpleNamespace(AutoTokenizer=object()),
}):
    SPEC.loader.exec_module(MODULE)


class FakeTokenizer:
    eos_token_id = 99

    def from_pretrained(self, name):
        return self

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [int(value) for value in text.split() if value.isdigit()]}


class FakeStream(list):
    def shard(self, num_shards, index):
        return self


class ScaleShardProvenanceTests(unittest.TestCase):
    def run_main(self, rows, non_capacity, domain_capacity):
        with tempfile.TemporaryDirectory() as temp:
            MODULE.NON_DOMAIN_CAPACITY = non_capacity
            MODULE.DOMAIN_CAPACITY = domain_capacity
            stream = FakeStream(rows)
            with patch.object(MODULE, "AutoTokenizer", FakeTokenizer()), patch.object(
                MODULE, "load_dataset", return_value=stream
            ), patch.object(sys, "argv", [str(SCRIPT), "--shard-index", "0", "--output-dir", temp]):
                MODULE.main()
            with open(Path(temp) / "part0_qa_candidates.tsv", encoding="utf-8") as f:
                candidates = list(csv.DictReader(f, delimiter="\t"))
            metadata = json.loads((Path(temp) / "part0_metadata.json").read_text(encoding="utf-8"))
            tokens = np.fromfile(Path(temp) / "part0_non_domain.bin", dtype=np.uint32)
            return candidates, metadata, tokens.tolist()

    def test_candidates_require_complete_write_and_preserve_start_offset(self):
        domain = next(f"site{i}.example" for i in range(1000) if MODULE.domain_bucket(f"site{i}.example") != MODULE.DOMAIN_BUCKET)
        rows = [
            {"domain": domain, "url": "https://same.example/a", "id": "first", "text": "1 2 3 born here"},
            {"domain": domain, "url": "https://same.example/b", "id": "truncated", "text": "4 5 6 founded here"},
        ]
        candidates, metadata, tokens = self.run_main(rows, non_capacity=6, domain_capacity=4)
        self.assertEqual(tokens, [1, 2, 3, 99, 4, 5])
        self.assertEqual([item["document_id"] for item in candidates], ["first"])
        self.assertEqual((int(candidates[0]["part_token_start"]), int(candidates[0]["part_token_end"])), (0, 4))
        self.assertEqual(metadata["counts"]["non_domain"], 6)
        self.assertEqual(metadata["documents"]["non_domain"], 2)

    def test_exact_fit_includes_eos_and_preserves_nonzero_offset(self):
        domain = next(f"site{i}.example" for i in range(1000)
                      if MODULE.domain_bucket(f"site{i}.example") != MODULE.DOMAIN_BUCKET)
        rows = [
            {"domain": domain, "id": "prefix", "text": "1 2"},
            {"domain": domain, "id": "exact", "text": "7 8 capital here"},
        ]
        candidates, _, tokens = self.run_main(rows, non_capacity=6, domain_capacity=4)
        self.assertEqual(tokens, [1, 2, 99, 7, 8, 99])
        self.assertEqual([item["document_id"] for item in candidates], ["exact"])
        self.assertEqual((int(candidates[0]["part_token_start"]), int(candidates[0]["part_token_end"])), (3, 6))

    def test_reserved_domain_is_not_a_candidate(self):
        domain = next(f"domain{i}.example" for i in range(1000) if MODULE.domain_bucket(f"domain{i}.example") == MODULE.DOMAIN_BUCKET)
        rows = [
            {"domain": domain, "url": "https://a.example/x", "id": "d1", "text": "1 2 born here"},
            {"domain": domain, "url": "https://b.example/y", "id": "d2", "text": "3 4"},
        ]
        candidates, metadata, _ = self.run_main(rows, non_capacity=8, domain_capacity=8)
        self.assertEqual(candidates, [])
        self.assertEqual(metadata["counts"]["domain"], 6)
        self.assertEqual(MODULE.DOMAIN_BUCKET, 0)


if __name__ == "__main__":
    unittest.main()
