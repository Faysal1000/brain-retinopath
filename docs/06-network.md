# Networks and training

Code: [model.py](../src/retinopath/model.py), [train.py](../src/retinopath/train.py) and
[jobs.py](../src/retinopath/jobs.py).

Each network maps a degraded scan to the reference fODF of the same subject. Training and validation subjects have
no retinotopy. The inputs are described in [05-preprocessing.md](05-preprocessing.md#network-input).

## Architectures

- **FODRefine.** The CSD fODF plus a correction from a residual 3D U-Net that reads the fODF and the anatomy. The
  last layer starts at zero, so training starts at CSD. The U-Net has three levels with 48, 96 and 192 channels,
  about 3.3 million parameters.
- **Signal U-Net.** The same U-Net on the signal input, without the residual connection.
- **Voxel MLP.** Per-voxel network on the signal input, four layers of width 256.
- **FOD-Net** (Zeng et al. 2022), re-implemented from its description and code. It predicts the residual of one
  voxel from its 9³ neighborhood, about 48 million parameters. With the same weights its output matches the
  authors' code to within 1e-15.

## Variants

| Variant | Network and loss |
|---|---|
| `path` | FODRefine, voxel loss and path loss |
| `voxel` | FODRefine, voxel loss |
| `onestep` | `path` with single-step directions instead of whole paths |
| `noanat` | `path` without anatomy |
| `wmseeds` | `path` with path seeds anywhere in white matter, not used in the paper |
| `signal` | Signal U-Net, voxel loss |
| `mlp` | Voxel MLP, voxel loss |
| `fodnet` | FOD-Net, voxel loss, 24³ patches in batches of 4 |

`path` and `voxel` are trained once per entry of `train_seeds`, the others with the first seed.

## Losses

    total = voxel + lambda_nonneg * nonneg + lambda_path * path / path length

- **Voxel loss:** mean squared error of the 45 coefficients in white matter, divided by the variance of the
  reference coefficients.
- **Non-negativity:** penalty on negative amplitudes at random voxels, weighted by white matter.
- **Path loss:** a differentiable deterministic tracker follows paths from 64 seeds under the cortex through the
  predicted and the reference fODF, from the same start directions. Each step is the weighted mean of the
  directions within `cone_deg` of the previous one, with weights (amplitude / maximum)^`sharpen`. The loss is the
  Huber distance in mm between the two paths, counted while the reference path stays in white matter. Path length
  grows from 4 to 40 steps of 0.625 mm over the first half of training.

## Training

- Random 48³ patches of training subjects and protocols, 70% centered near V1 to V3.
- AdamW with cosine decay, 60 epochs of 500 steps, batch of 16.
- After each epoch the voxel loss and the path error are computed on the validation subjects. `best.pt` keeps the
  weights with the lowest path error and is used for inference.
- `last.pt` is the checkpoint for resuming. Resumed runs restore the random streams.
- Each run writes to `outputs/models/<variant>_s<seed>/` and `outputs/logs/<variant>_s<seed>.log`.
- One run can also be started by hand: `python -m retinopath.train --variant path --seed 0 [--dev]`.

## Inference

The whole crop goes through the network at once. The prediction is zeroed outside white matter and saved like a
classical fODF under the name `net_<variant>_s<seed>`. It is then tracked and scored like CSD.
