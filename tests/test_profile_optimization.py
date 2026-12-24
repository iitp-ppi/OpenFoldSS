"""CPU regression checks for the pilot profile and SG coordinate conventions."""
import tempfile
import unittest
from pathlib import Path

import torch

from msa_optimize_openfold import profile_optimization as opt
from msa_optimize_openfold.model.primitives import Attention
from msa_optimize_openfold.model.structure_module import InvariantPointAttention
from msa_optimize_openfold.utils.rigid_utils import Rigid


class ProfileTests(unittest.TestCase):
    @torch.no_grad()
    def test_cpu_attention_paths(self):
        s, z, mask = torch.randn(3, 8), torch.randn(3, 3, 4), torch.ones(3)
        attn = Attention(8, 8, 8, 4, 2)
        attn.linear_o.weight.normal_()
        torch.testing.assert_close(attn(s, s, use_memory_efficient_kernel=True), attn(s, s))
        ipa = InvariantPointAttention(8, 4, 4, 2, 2, 2)
        ipa.linear_out.weight.normal_()
        rigid = Rigid.identity((3,), requires_grad=False)
        torch.testing.assert_close(ipa(s, z, rigid, mask, inplace_safe=True), ipa(s, z, rigid, mask))

    def test_only_last_profile_changes_and_padding_has_no_gradient(self):
        for passes in (1, 4):
            msa = torch.ones(2, 3, 49, passes)
            valid = torch.tensor([[True, True, True], [False, False, False]])
            base = msa[..., 25:48, -1]
            weight = torch.nn.Parameter(torch.ones_like(base))
            bias = torch.nn.Parameter(torch.zeros_like(base))
            value, profile = opt.transform_msa_profile(msa, valid, weight, bias)
            self.assertTrue(torch.equal(value, msa))
            optimizer = torch.optim.Adam([dict(params=[weight], lr=1.0), dict(params=[bias], lr=0.05)])
            opt.step_profile(optimizer, weight, bias, profile.sum())
            torch.testing.assert_close(weight.grad, base * bias.grad)
            torch.testing.assert_close(weight[valid], torch.zeros_like(weight[valid]))
            torch.testing.assert_close(bias[valid], torch.full_like(bias[valid], -0.05))
            value, profile = opt.transform_msa_profile(msa, valid, weight, bias)
            expected = msa.clone()
            expected[0, :, 25:48, -1] = -0.05
            torch.testing.assert_close(value, expected)
            self.assertTrue(torch.equal(msa, torch.ones_like(msa)))

    def test_sg_loss_and_atom_mask(self):
        xyz = torch.zeros(3, 37, 3)
        xyz[:, opt.SG, 0] = torch.tensor([0., 2., 5.])
        xyz.requires_grad_()
        mask = torch.ones(3, 37)
        rows = torch.tensor([[0, 1], [1, 2]])
        loss, distances = opt.ss_distance_loss(xyz, mask, rows, 2.)
        self.assertEqual(distances.tolist(), [2., 3.])
        self.assertEqual(loss.item(), 0.5)
        loss.backward()
        self.assertEqual(xyz.grad[2, opt.SG, 0].item(), 1.)
        mask[2, opt.SG] = 0
        with self.assertRaisesRegex(ValueError, "no SG"):
            opt.ss_distance_loss(xyz, mask, rows, 2.)

    def test_restraint_mapping_and_invalid_rows(self):
        # A padded row and a different coordinate order expose direct-index errors.
        batch = dict(residue_index=torch.tensor([[2], [0], [1], [0]]),
                     seq_mask=torch.tensor([[1], [1], [1], [0]]),
                     aatype=torch.tensor([[4], [4], [0], [0]]))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "toy.csv"
            path.write_text("0,2,3\n")
            pairs, rows = opt.load_restraints(path, "CAC", batch)
            self.assertEqual(pairs, [(0, 2)])
            self.assertEqual(rows.tolist(), [[1, 0]])
            for bad in ("", "1,2,3", "0,0,3", "0,2,3\n2,0,3", "0,2,4", "0,3,3"):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    opt.load_restraints(path, "CAC", batch)


if __name__ == "__main__":
    unittest.main()
