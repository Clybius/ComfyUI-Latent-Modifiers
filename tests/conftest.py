import tempfile
import shutil
from pathlib import Path
from typing import Generator, Any, Dict

import pytest
import torch
import numpy as np


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for test files."""
    temp_path = Path(tempfile.mkdtemp())
    try:
        yield temp_path
    finally:
        shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Provide a mock configuration for testing."""
    return {
        "device": "cpu",
        "dtype": torch.float32,
        "random_seed": 42,
        "test_mode": True,
    }


@pytest.fixture
def sample_tensor_2d() -> torch.Tensor:
    """Create a sample 2D tensor for testing."""
    torch.manual_seed(42)
    return torch.randn(32, 32)


@pytest.fixture
def sample_tensor_3d() -> torch.Tensor:
    """Create a sample 3D tensor for testing (channels, height, width)."""
    torch.manual_seed(42)
    return torch.randn(3, 32, 32)


@pytest.fixture
def sample_tensor_4d() -> torch.Tensor:
    """Create a sample 4D tensor for testing (batch, channels, height, width)."""
    torch.manual_seed(42)
    return torch.randn(2, 3, 32, 32)


@pytest.fixture
def sample_image_tensor() -> torch.Tensor:
    """Create a sample image tensor with values in [0, 1] range."""
    torch.manual_seed(42)
    return torch.rand(3, 64, 64)


@pytest.fixture
def random_generator() -> torch.Generator:
    """Create a seeded random generator for reproducible tests."""
    generator = torch.Generator()
    generator.manual_seed(42)
    return generator


@pytest.fixture
def numpy_random_state():
    """Set and restore numpy random state for reproducible tests."""
    original_state = np.random.get_state()
    np.random.seed(42)
    yield
    np.random.set_state(original_state)


@pytest.fixture(autouse=True)
def set_torch_seed():
    """Automatically set torch seed for all tests."""
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)


@pytest.fixture
def device() -> torch.device:
    """Get the appropriate device for testing (CPU unless CUDA is available and requested)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def small_test_tensor() -> torch.Tensor:
    """Create a small tensor for quick unit tests."""
    return torch.tensor([[1.0, 2.0], [3.0, 4.0]])


@pytest.fixture
def zero_tensor() -> torch.Tensor:
    """Create a tensor filled with zeros."""
    return torch.zeros(4, 4)


@pytest.fixture
def ones_tensor() -> torch.Tensor:
    """Create a tensor filled with ones."""
    return torch.ones(4, 4)