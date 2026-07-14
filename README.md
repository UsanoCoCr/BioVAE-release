# BioVAE: Biomechanics-Guided Residual Approach to Generalizable Human Motion Generation and Estimation

[![arXiv](https://img.shields.io/badge/arXiv-2503.06151-b31b1b.svg)](https://arxiv.org/abs/2503.06151)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official PyTorch implementation of the paper
**"Biomechanics-Guided Residual Approach to Generalizable Human Motion Generation and Estimation"**
(accepted to *IEEE Transactions on Multimedia*, TMM).

BioVAE is a biomechanics-aware framework for physically plausible human motion synthesis. Its core ideas are:

1. **Biomechanical residual signals.** Muscle electromyography (EMG) signals and kinematic features are combined with acceleration constraints, enabling physically plausible motion **without** running any physics simulation.
2. **Diffusion coupling.** The biomechanical module is coupled with a diffusion backbone for stable, end-to-end training.
3. **Biomechanical priors.** These priors promote strong generalization across diverse motion **generation** and **estimation** tasks.

The diffusion backbone builds on the [StableMoFusion](https://github.com/h-y1heng/StableMoFusion) framework.

---

## Table of Contents
- [Installation](#installation)
- [Data and Pretrained Weights](#data-and-pretrained-weights)
- [Quick Start (Generation)](#quick-start-generation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Footskate Cleanup (vGRF)](#footskate-cleanup-vgrf)
- [Mesh Visualization](#mesh-visualization)
- [Acknowledgments](#acknowledgments)
- [Citation](#citation)
- [License](#license)

---

## Installation

The code was tested on an `NVIDIA A100` GPU with:

* miniconda3 / anaconda3
* Python 3.8+
* PyTorch 1.10

a. Create and activate a conda environment.

```shell
conda create -n biovae python=3.8 -y
conda activate biovae
```

b. Install PyTorch following the [official instructions](https://pytorch.org/). Make sure your compilation CUDA version and runtime CUDA version match.

```shell
conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 cudatoolkit=11.3 -c pytorch -c conda-forge
```

c. Install the remaining Python requirements.

```shell
pip install -r requirements.txt
```

d. Install ffmpeg for visualization.

```shell
conda install ffmpeg x264=20131218 -c conda-forge
```

e. For fp16 inference, patch the `LayerNorm` module in the installed CLIP package
(`.../site-packages/clip/model.py`) so it handles fp16:

```python
class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        if self.weight.dtype == torch.float32:
            orig_type = x.dtype
            ret = super().forward(x.type(torch.float32))
            return ret.type(orig_type)
        else:
            return super().forward(x)
```

---

## Data and Pretrained Weights

Download and arrange the following resources. Large binaries (model weights, datasets)
are **not** shipped with this repository — download them separately from the linked sources.

### 1. Datasets

* **HumanML3D** — follow the instructions in [HumanML3D](https://github.com/EricGuo5513/HumanML3D), then copy the processed dataset into this repo:

  ```shell
  cp -r ../HumanML3D/HumanML3D ./data/HumanML3D
  ```

* **KIT-ML** — obtain it from [HumanML3D](https://github.com/EricGuo5513/HumanML3D) (no extra processing needed) and place it under `./data/KIT-ML`.

### 2. Evaluation models

We use the same evaluation protocol as [text-to-motion](https://github.com/EricGuo5513/text-to-motion).
Download the pretrained contrastive models for
[t2m](https://drive.google.com/file/d/1DSaKqWX2HlwBtVH5l7DdW96jeYUIXsOP/view) and
[kit](https://drive.google.com/file/d/1tX79xk0fflp07EZ660Xz1RAFE33iEyJR/view) (for FID and precision),
the `length_est_bigru` length estimator, and the
[GloVe data](https://drive.google.com/drive/folders/1qxHtwffhfI4qMwptNW6KJEDuT6bduqO7).

### 3. SMPL body model

Download [SMPL-H](https://mano.is.tue.mpg.de) and place its base data (e.g.
`J_regressor_extra.npy`, `smpl_mean_params.npz`, and the SMPL model files) under `./data/base_data`.
This is required for the vGRF / footskate module (see [`utils/smpl.py`](utils/smpl.py)).

### 4. Trained checkpoints (BioVAE)

Download the BioVAE diffusion checkpoints and the pretrained biomechanics (EMG) models,
then arrange them as shown below.

> **Note:** add your own release URLs for the BioVAE checkpoints and muscle models here before publishing.

### Expected directory layout

```text
BioVAE
├── data
│   ├── glove
│   │   ├── our_vab_data.npy
│   │   ├── our_vab_idx.pkl
│   │   └── our_vab_words.pkl
│   ├── pretrained_models
│   │   ├── kit/text_mot_match/model/finest.tar
│   │   └── t2m
│   │       ├── text_mot_match/model/finest.tar
│   │       └── length_est_bigru/model/finest.tar
│   ├── base_data                 # SMPL-H base data (J_regressor_extra.npy, smpl_mean_params.npz, ...)
│   ├── HumanML3D/                # new_joint_vecs, new_joints, texts, Mean.npy, Std.npy, *.txt
│   ├── KIT-ML/                   # same structure as HumanML3D
│   ├── t2m_mean.npy
│   └── t2m_std.npy
├── checkpoints
│   ├── t2m
│   │   └── gru_w_loss            # main text-to-motion model
│   │       ├── meta/{mean.npy, std.npy}
│   │       ├── model/latest.tar
│   │       └── opt.txt
│   ├── kit
│   │   └── kit_gru
│   │       ├── meta/{mean.npy, std.npy}
│   │       ├── model/latest.tar
│   │       └── opt.txt
│   ├── muscle                    # pretrained biomechanics (EMG) models
│   │   ├── pose2emgmodel.pth
│   │   ├── emg2posemodel.pth
│   │   └── fullpose2emgmodel.pth
│   └── footskate
│       ├── underpressure_pretrained.tar
│       └── t2m_pretrained.tar
└── analyse
    ├── t2m_mean.npy
    ├── t2m_std.npy
    ├── kit_mean.npy
    └── kit_std.npy
```

The `meta/*.npy` files hold the per-checkpoint normalization statistics; the
`analyse/*_mean.npy` / `analyse/*_std.npy` files are the evaluation statistics
(as in [text-to-motion](https://github.com/EricGuo5513/text-to-motion)).

### 5. UnderPressure (for footskate cleanup)

Clone the [UnderPressure code](https://github.com/InterDigitalInc/UnderPressure) into `./UnderPressure/`.
To let it be imported via `python -m`, update the relative imports inside `./UnderPressure/*.py`, e.g.:

* replace `import util` with `from UnderPressure import util` in `UnderPressure/anim.py`;
* replace `import anim, metrics, models, util` with `from UnderPressure import anim, metrics, models, util` in `UnderPressure/demo.py`.

---

## Quick Start (Generation)

```shell
# Generate from a single prompt.
# The unit of --motion_length is seconds (e.g. a 4-second motion).
python -m scripts.generate --text_prompt "a man kicks something or someone with his left leg." --motion_length 4

# Generate from a text file, one prompt per line, with per-prompt lengths (unit: frames).
python -m scripts.generate --footskate_cleanup --input_text ./assets/prompts.txt --input_lens ./assets/motion_lens.txt

# Generate from a text file with a single shared motion length.
python -m scripts.generate --footskate_cleanup --input_text ./assets/prompts.txt --motion_length 4

# Generate with a specific checkpoint / options file.
python -m scripts.generate --text_prompt "a person walks while holding on to handrails." \
    --opt_path ./checkpoints/t2m/gru_w_loss/opt.txt --gpu_id 0 --no_fp16
```

You may also set:

* `--gpu_id` — device id.
* `--diffuser_name` — sampler type (`ddpm`, `ddim`, `dpmsolver`, ...); see [`config/diffuser_params.yaml`](config/diffuser_params.yaml).
* `--num_inference_steps` — number of denoising steps at inference.
* `--seed` — random seed.
* `--motion_length` — length in seconds.
* `--opt_path` — options file of the checkpoint to load.
* `--footskate_cleanup` — enable the footskate-cleanup module in the diffusion pipeline.

Outputs are written to the checkpoint's sample directory:

* `output_dir/joints_npy/xx.npy` — the xyz joint sequence of the generated motion.
* `output_dir/xx.mp4` — the rendered animation.

The result looks something like:

![example](./assets/wave.gif)

You can also launch the interactive Gradio demo:

```shell
python demo.py
```

---

## Training

Training uses [Accelerate](https://github.com/huggingface/accelerate). The example
[`1gpu.yaml`](1gpu.yaml) configures single-GPU training; provide your own
`--config_file` for multi-GPU runs.

**HumanML3D**

```shell
accelerate launch --config_file 1gpu.yaml -m scripts.train \
    --name gru_w_loss --model-ema --dataset_name t2m \
    --is_continue --opt_path ./checkpoints/t2m/gru_w_loss/opt.txt --num_train_steps 70000
```

**KIT-ML**

```shell
accelerate launch --config_file 1gpu.yaml -m scripts.train \
    --name kit_gru --model-ema --dataset_name kit --num_train_steps 30000
```

---

## Evaluation

**HumanML3D**

```shell
python -m scripts.evaluation --opt_path ./checkpoints/t2m/gru_w_loss/opt.txt --gpu_id 0 --no_fp16 --which_ckpt latest
```

**KIT-ML**

```shell
python -m scripts.evaluation --opt_path ./checkpoints/kit/kit_gru/opt.txt --gpu_id 0 --no_fp16 --which_ckpt latest
```

Evaluation results are saved under the corresponding `checkpoints/.../eval` directory.

---

## Footskate Cleanup (vGRF)

To train your own vertical ground-reaction-force (vGRF) model used for footskate cleanup,
download [SMPL-H](https://mano.is.tue.mpg.de) into `./data/base_data` and run:

```shell
python -m scripts.train_UnderPressure_model --dataset_name t2m
```

---

## Mesh Visualization

To render the generated motions as a mesh (as in the video below), follow
[MLD](https://github.com/ChenFengYe/motion-latent-diffusion#-visualization) using the exported `.npy` files.

![example](./assets/output.gif)

---

## Acknowledgments

This code builds on the shoulders of several excellent projects. We thank the authors of
[StableMoFusion](https://github.com/h-y1heng/StableMoFusion),
[text-to-motion](https://github.com/EricGuo5513/text-to-motion),
[MDM](https://github.com/GuyTevet/motion-diffusion-model),
[MotionDiffuse](https://github.com/mingyuan-zhang/MotionDiffuse),
[GMD](https://github.com/korrawe/guided-motion-diffusion),
[MLD](https://github.com/ChenFengYe/motion-latent-diffusion), and
[UnderPressure](https://github.com/InterDigitalInc/UnderPressure).

## Citation

If you find this work useful, please consider citing:

```bibtex
@article{kang2025biovae,
  title   = {Biomechanics-Guided Residual Approach to Generalizable Human Motion Generation and Estimation},
  author  = {Kang, Zixi and Wang, Xinghan and Mu, Yadong},
  journal = {IEEE Transactions on Multimedia},
  year    = {2025},
  note    = {arXiv:2503.06151}
}
```

## License

This code is released under the [MIT License](LICENSE).

Note that this project depends on third-party libraries (CLIP, Diffusers, SMPL-X, PyTorch3D, ...)
and datasets that each carry their own licenses, which must also be respected.
