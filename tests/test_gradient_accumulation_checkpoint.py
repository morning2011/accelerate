# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for checkpoint recovery mid gradient-accumulation window.

A checkpoint saved after only some microsteps of an accumulation window must also persist the
accumulated gradients (and the window progress). Otherwise a newly created ``Accelerator``
restores the microstep counter but loses the partial gradient sum, so the first optimizer step of
the resumed window is computed from too few microbatches and the final parameters diverge from
an uninterrupted run.
"""

import os

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from accelerate import Accelerator
from accelerate.state import AcceleratorState, GradientState
from accelerate.utils import GRADIENT_ACCUMULATION_STATE_NAME, set_seed


@pytest.fixture(autouse=True)
def _reset_accelerate_singletons():
    # Mirror `AccelerateTestCase.tearDown`: the Accelerator/Gradient states are process-wide
    # singletons and a test that drives `accelerate.accumulate` leaves `sync_gradients` at its
    # last value, which would gate `AcceleratedOptimizer.step` in later tests in the same process.
    AcceleratorState._reset_state(True)
    GradientState._reset_state()
    yield
    AcceleratorState._reset_state(True)
    GradientState._reset_state()


TOL = 1e-7
NUM_STEPS = 4
NUM_MICROBATCHES = NUM_STEPS * 6
INPUT_DIM = 16
BATCH_SIZE = 8
BOUNDARY_OVERHEAD_LIMIT = 64 * 1024
MID_WINDOW_SIZE_RATIO = 1.05


class SmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


def build_dataloader():
    generator = torch.Generator().manual_seed(1234)
    num_samples = NUM_MICROBATCHES * BATCH_SIZE
    x = torch.randn(num_samples, INPUT_DIM, generator=generator)
    true_weight = torch.randn(INPUT_DIM, 1, generator=generator)
    y = x @ true_weight + 0.01 * torch.randn(num_samples, 1, generator=generator)
    return DataLoader(TensorDataset(x, y), batch_size=BATCH_SIZE, shuffle=False)


def build_accelerator_and_objects(num_steps=NUM_STEPS):
    set_seed(20261208)
    torch.set_num_threads(1)
    accelerator = Accelerator(gradient_accumulation_steps=num_steps)
    model = SmallMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    dataloader = build_dataloader()
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    return accelerator, model, optimizer, dataloader


def train(accelerator, model, optimizer, dataloader, stop_after=None):
    microbatch = 0
    for batch in dataloader:
        with accelerator.accumulate(model):
            x, y = batch
            loss = nn.functional.mse_loss(model(x), y)
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                optimizer.step()
                optimizer.zero_grad()
        microbatch += 1
        if stop_after is not None and microbatch == stop_after:
            return
    assert stop_after is None


def final_parameters(model):
    return {name: param.detach().cpu().clone() for name, param in model.state_dict().items()}


def max_abs_difference(params_a, params_b):
    return max((params_a[name] - params_b[name]).abs().max().item() for name in params_a)


def gradient_state_files(checkpoint_dir):
    return [
        path
        for path in sorted(os.listdir(checkpoint_dir))
        if path.startswith(f"{GRADIENT_ACCUMULATION_STATE_NAME}_") and path.endswith(".safetensors")
    ]


def gradient_bytes_per_process(model):
    return sum(param.numel() * param.element_size() for param in model.parameters())


@pytest.mark.parametrize("pause_microstep", range(1, NUM_STEPS + 1))
def test_resume_from_mid_window_checkpoint_matches_uninterrupted(tmp_path, pause_microstep):
    # Uninterrupted reference run.
    accelerator, model, optimizer, dataloader = build_accelerator_and_objects()
    train(accelerator, model, optimizer, dataloader)
    reference = final_parameters(model)
    grad_bytes = gradient_bytes_per_process(model)

    # Run up to the pause microstep and save a checkpoint (new objects are used on resume below).
    checkpoint_dir = tmp_path / f"checkpoint_m{pause_microstep}"
    accelerator, model, optimizer, dataloader = build_accelerator_and_objects()
    train(accelerator, model, optimizer, dataloader, stop_after=pause_microstep)
    accelerator.save_state(str(checkpoint_dir))

    grad_files = gradient_state_files(checkpoint_dir)
    assert len(grad_files) == 1
    grad_state_size = sum((checkpoint_dir / name).stat().st_size for name in grad_files)

    if pause_microstep == NUM_STEPS:
        # At a complete window the optimizer has consumed the gradients: only the tiny progress
        # marker may be added to the checkpoint.
        assert grad_state_size <= BOUNDARY_OVERHEAD_LIMIT
    else:
        # Mid-window: the added state is essentially one copy of the gradients of this process.
        assert grad_state_size <= MID_WINDOW_SIZE_RATIO * grad_bytes

    # Resume with brand-new Accelerator / model / optimizer / dataloader objects.
    accelerator, model, optimizer, dataloader = build_accelerator_and_objects()
    accelerator.load_state(str(checkpoint_dir))
    assert accelerator.step == pause_microstep
    dataloader = accelerator.skip_first_batches(dataloader, accelerator.step)
    train(accelerator, model, optimizer, dataloader)

    resumed = final_parameters(model)
    assert max_abs_difference(reference, resumed) <= TOL


def test_legacy_checkpoint_without_gradient_state_still_loads(tmp_path):
    accelerator, model, optimizer, dataloader = build_accelerator_and_objects()
    train(accelerator, model, optimizer, dataloader, stop_after=1)
    checkpoint_dir = tmp_path / "legacy_checkpoint"
    accelerator.save_state(str(checkpoint_dir))

    # Simulate a checkpoint produced by an older Accelerate version: no gradient state file.
    for name in gradient_state_files(checkpoint_dir):
        os.remove(checkpoint_dir / name)
    assert gradient_state_files(checkpoint_dir) == []

    accelerator, model, optimizer, dataloader = build_accelerator_and_objects()
    accelerator.load_state(str(checkpoint_dir))
    assert accelerator.step == 1
    # The loaded objects remain usable for another microstep.
    dataloader = accelerator.skip_first_batches(dataloader, accelerator.step)
    train(accelerator, model, optimizer, dataloader, stop_after=1)
