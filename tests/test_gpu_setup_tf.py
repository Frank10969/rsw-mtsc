from __future__ import annotations

import random


def test_setup_blackwell_env_no_op_without_cuda_nvcc(monkeypatch):
    import lib.gpu_setup_tf as g

    monkeypatch.delenv("XLA_FLAGS", raising=False)
    original_path = "fake-path"
    monkeypatch.setenv("PATH", original_path)

    import builtins

    real_import = builtins.__import__

    def reject_cuda_nvcc(name, *args, **kwargs):
        if name == "nvidia.cuda_nvcc":
            raise ImportError("simulated missing cuda_nvcc")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_cuda_nvcc)
    g.setup_blackwell_env()

    import os

    assert "XLA_FLAGS" not in os.environ
    assert os.environ["PATH"] == original_path


def test_patch_tfkeras_randint_casts_floats_to_int():
    import lib.gpu_setup_tf as g

    g.patch_tfkeras_randint()
    rng = random.Random(0)
    value = rng.randint(1.0, 10.0)
    assert isinstance(value, int)
    assert 1 <= value <= 10


def test_patch_tfkeras_randint_idempotent_under_chained_int_args():
    import lib.gpu_setup_tf as g

    g.patch_tfkeras_randint()
    g.patch_tfkeras_randint()
    rng = random.Random(0)
    assert isinstance(rng.randint(1, 9), int)
    assert isinstance(rng.randint(1.0, 1e6), int)
