import random

import numpy as np
import torch


def setup_random_seed(seed: int) -> None:
    """Seed all random number generators."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
