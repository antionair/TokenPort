import unittest
from unittest.mock import patch

import torch

from pkm import ProductKeyMemory


class ProductKeyMemoryRoutingTest(unittest.TestCase):
    def make_pkm(self, sparse_offload=False):
        return ProductKeyMemory(4, n_values=16, heads=1, top_k=2, d_query=2,
                                sparse_offload=sparse_offload)

    def test_random_replacement_records_rows_actually_read(self):
        pkm = self.make_pkm(sparse_offload=True)
        pkm.random_replace = True
        pkm.values.data.copy_(torch.arange(16).unsqueeze(1).expand(-1, 4))
        replacement = []

        def choose_different_rows(indices, high):
            expected = (indices + 1) % high
            replacement.append(expected)
            return expected

        with patch("torch.randint_like", side_effect=choose_different_rows):
            pkm(torch.randn(1, 4))

        expected = replacement[0]
        torch.testing.assert_close(pkm.last_indices, expected)
        torch.testing.assert_close(pkm.last_selected_indices, expected.cpu())
        torch.testing.assert_close(pkm.last_selected, pkm.values[expected.cpu()])

    def test_default_path_records_rows_actually_read(self):
        pkm = self.make_pkm(sparse_offload=True)
        pkm(torch.randn(1, 4))
        torch.testing.assert_close(pkm.last_indices, pkm.last_selected_indices)


if __name__ == "__main__":
    unittest.main()
