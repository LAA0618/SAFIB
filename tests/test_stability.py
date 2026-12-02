"""Numerical checks and a self-contained CPU training integration test."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import uuid

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from common.stable_svd import stable_bands, check_finite_output
from common.trainer import Trainer
from models.safib import TaskAwareFrequencyFusion


class StabilityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_reconstruction_and_gradient_check(self):
        torch.manual_seed(7)
        matrix = torch.randn(12, 6, dtype=torch.float64, requires_grad=True)
        bands = stable_bands(matrix, 3)
        self.assertTrue(torch.allclose(sum(bands), matrix, atol=1e-12, rtol=1e-12))
        self.assertTrue(torch.autograd.gradcheck(lambda x: torch.stack(stable_bands(x, 3)), (matrix,), fast_mode=True))

    def test_repeated_and_zero_spectra_have_finite_gradients(self):
        for matrix in [torch.eye(8, dtype=torch.float64), torch.zeros(12, 8, dtype=torch.float64)]:
            matrix.requires_grad_()
            weight = torch.arange(matrix.numel(), dtype=torch.float64).reshape(matrix.shape)
            sum(((k + 1) * band * weight).sum() for k, band in enumerate(stable_bands(matrix, 2))).backward()
            self.assertTrue(bool(torch.isfinite(matrix.grad).all()))

    def test_float32_gradient_matches_native_away_from_degeneracy(self):
        torch.manual_seed(42)
        matrix = torch.randn(128, 8, requires_grad=True)
        weights = torch.randn(2, 128, 8)
        stable = sum((band * weights[k]).sum() for k, band in enumerate(stable_bands(matrix, 2)))
        stable_grad, = torch.autograd.grad(stable, matrix)
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        native = sum(((u[:, k*4:k*4+4] @ torch.diag(s[k*4:k*4+4]) @ vh[k*4:k*4+4]) * weights[k]).sum() for k in range(2))
        native_grad, = torch.autograd.grad(native, matrix)
        self.assertTrue(torch.allclose(stable_grad, native_grad, atol=2e-4, rtol=2e-4))

    def test_nonfinite_loss_and_raw_outputs_are_rejected(self):
        for invalid in [float('nan'), float('inf')]:
            with self.assertRaises(FloatingPointError):
                Trainer._check_nan(None, torch.tensor(invalid))
            with self.assertRaises(FloatingPointError):
                check_finite_output(torch.nn.Identity(), (), (torch.ones(2), torch.tensor(invalid)))

    def test_nonfinite_gradient_rejected_before_update(self):
        parameter = torch.nn.Parameter(torch.ones(2))
        parameter.grad = torch.tensor([float('nan'), 1.0])
        with self.assertRaises(RuntimeError):
            torch.nn.utils.clip_grad_norm_([parameter], max_norm=5, error_if_nonfinite=True)
        self.assertTrue(torch.equal(parameter.detach(), torch.ones(2)))

    def test_full_coupled_ib_preserved(self):
        fusion = TaskAwareFrequencyFusion(3, 6)
        delta = torch.tensor([[.3, .2, .1]], dtype=torch.float64)
        actual = fusion.ib_surrogate_loss_from_gate(1 + delta, alpha=1, mu=1, phi_plus=0)
        self.assertAlmostEqual(float(actual), .14 + np.sqrt(.14 + 1e-12) * .6, places=12)

    def test_standalone_cpu_training(self):
        token = uuid.uuid4().hex[:10]
        fixture = PROJECT / 'tests/_fixtures' / token
        folder = fixture / 'baby'
        folder.mkdir(parents=True)
        users, items = 80, 96
        with (folder / 'baby.inter').open('w', encoding='utf-8') as stream:
            stream.write('userID\titemID\tx_label\n')
            for user in range(users):
                for j in range(10):
                    label = 0 if j < 8 else j - 7
                    stream.write(f'{user}\t{(user * 7 + j) % items}\t{label}\n')
        rng = np.random.default_rng(123)
        np.save(folder / 'image_feat.npy', rng.normal(size=(items, 128)).astype(np.float32))
        np.save(folder / 'text_feat.npy', rng.normal(size=(items, 64)).astype(np.float32))
        np.save(folder / 'missing_items_0.666.npy', {'t': np.arange(16), 'v': np.arange(16, 32), 'all': np.arange(32, 64)})
        output = PROJECT / 'tests/_runs' / token
        output.parent.mkdir(parents=True, exist_ok=True)
        log = output.parent / (token + '.log')
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
        with log.open('w', encoding='utf-8') as stream:
            result = subprocess.run([sys.executable, str(PROJECT / 'run.py'), '--cpu', '--cpu_threads', '1',
                                     '--data_root', str(fixture), '--output_dir', str(output),
                                     '--epochs', '2', '--verification_only'], cwd=PROJECT / 'tests',
                                    env=env, stdout=stream, stderr=stream, timeout=120)
        self.assertEqual(result.returncode, 0, log.read_text(encoding='utf-8', errors='replace')[-5000:])
        status = json.loads((output / 'status.json').read_text(encoding='utf-8'))
        self.assertEqual(status['status'], 'completed')
        self.assertTrue(status['verification_only'])
        diagnostics = json.loads((output / 'numerical_diagnostics.json').read_text(encoding='utf-8'))
        self.assertEqual(diagnostics['gradient_implementation'], 'band_projector_hybrid_v2')
        self.assertEqual(diagnostics['gradient_steps'], 2)
        self.assertIn(diagnostics['best_epoch'], [1, 2])


if __name__ == '__main__':
    unittest.main()
