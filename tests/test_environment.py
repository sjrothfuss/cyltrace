import pytest
import torch

import cyltrace


def test_package_imports():
    assert cyltrace.__version__


@pytest.mark.gpu
def test_cuda_devices_usable():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    for i in range(torch.cuda.device_count()):
        x = torch.ones(8, device=f"cuda:{i}")
        assert (x * 2).sum().item() == 16
