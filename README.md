# CoMaFT: Competitive margin fine-tuning for adversarially robust image classification with vision-language models

**Yixuan Chen¹ · Xiaolong Xu²**  
¹ School of Computer Science, Nanjing University of Posts and Telecommunications  
² The State Key Laboratory of Tibetan Intelligence, Nanjing University of Posts and Telecommunications

CoMaFT adapts CLIP to a known class vocabulary using training images without image-level supervision. Teacher-guided competitor selection uses the clean teacher to define which classes compete with its preferred class. Teacher-relative competitive risk uses the adversarial student's current logits to prioritize the largest shortfall from the teacher's margins within that set. Conditional distillation over all nonanchor classes complements the margin loss. The same objective guides both perturbation generation and updates to the student visual encoder.

<p align="center">
  <img src="./image/framework.png" alt="Overview of CoMaFT" width="100%">
</p>

## AGFT setup

This repository contains the CoMaFT-specific trainer and objective. Obtain the model
and dataset utilities from the [official AGFT repository](https://github.com/YuboCui/AGFT)
at revision `0031a8fb105fbf6496d92c7e2db2ab4fa669b191`. Keep the two checkouts side by side.
If you already have a local copy, use its path in the copy command.

```bash
git clone https://github.com/YuboCui/AGFT.git
git -C AGFT checkout --detach 0031a8fb105fbf6496d92c7e2db2ab4fa669b191
git clone https://github.com/YixuanChan92/CoMaFT.git
cp CoMaFT/CoMaFT.py CoMaFT/comaft_core.py AGFT/
cd AGFT
```

## Installation

Use Python 3.11 with PyTorch 2.7.1 and torchvision 0.22.1 (CUDA 12.6 wheels).
Run the remaining commands from the `AGFT/` working directory. Its
`requirements.txt` supplies the pinned dependencies used by the training and
evaluation entry points, including NumPy and timm. Install OpenAI CLIP separately.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install "git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
python -m pip install -r requirements.txt
```

## Data and pretrained weights

Prepare ImageNet ILSVRC2012 in the torchvision layout. The root contains `meta.bin` and `train/<wnid>/`. For evaluation, also prepare `val/<wnid>/`. Training uses the full 1,281,167-image split across 1,000 classes. The loader uses AGFT's ImageNet class vocabulary to form prompts of the form `This is a photo of a {}.`. The training objective does not use image-level ground-truth labels.

Pass the original OpenAI CLIP ViT-B/32 checkpoint (`ViT-B-32.pt`) to the trainer. Both visual encoders start from these weights. The installed CLIP package can download the checkpoint to a local directory.

```bash
python -c "import clip; clip.load('ViT-B/32', device='cpu', download_root='weights')"
```

## Training

```bash
python CoMaFT.py \
    --imagenet-root /path/to/ILSVRC2012 \
    --clip-checkpoint weights/ViT-B-32.pt \
    --output-dir ./outputs/comaft_seed0 \
    --seed 0 \
    --device cuda:0
```

The trainer fine-tunes ViT-B/32 for 10 epochs with a batch size of 256 on a single CUDA device. It updates only the student visual encoder and writes its weights to `final.pth` in the output directory. For a new run, use a fresh output directory. To resume from `last.pt` with `--resume`,
reuse the same arguments and byte-identical copies of the two CoMaFT files and
AGFT's `clip_model.py`, `clip_dataset.py` and `utils.py`. The trainer records
their SHA-256 hashes in `identity.json` and checks them on resume.

## Evaluation

AGFT's `main.py` loads the visual weights from `final.pth` into CLIP ViT-B/32. The command uses the default validation suite, including ImageNet. Set `--imagenet_root` to the prepared ImageNet root and `--root` to the directory for the other datasets.

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 main.py \
    --method AGFT --model ViT-B/32 --use_float --enable_amp \
    --root /path/to/datasets --imagenet_root /path/to/ILSVRC2012 \
    --save_dir ./outputs/comaft_seed0 --weight_path final.pth \
    --val_attack None
```

For PGD20, use `--val_attack PGD --val_eps 1/255 --val_alpha 1/255 --val_steps 20` in place of `--val_attack None`. AGFT's `--val_attack AA` selects its `rand` variant. The 50k result below
comes from the separate four-component standard AutoAttack protocol described
in the manuscript's supplementary material.

## Main results

Matched ViT-B/32 evaluation on ImageNet. Values are accuracies in percent. The adversarial evaluations use an ℓ∞ budget of `1/255`.

| Method | Clean | PGD20 | Standard AA (50k) |
| --- | ---: | ---: | ---: |
| AGFT | 60.12 | 44.74 | 38.20 |
| CoMaFT | **61.32** | **50.57** | **46.75** |

CoMaFT improves robust accuracy by 5.83 percentage points under PGD20 and 8.56 points under full standard AutoAttack.

## Acknowledgements

CoMaFT builds on the CLIP model wrapper, data pipeline and training utilities from [AGFT](https://github.com/YuboCui/AGFT). The source is pinned to [revision `0031a8f`](https://github.com/YuboCui/AGFT/tree/0031a8fb105fbf6496d92c7e2db2ab4fa669b191). The CoMaFT trainer and loss are in [CoMaFT.py](CoMaFT.py) and [comaft_core.py](comaft_core.py).

## Citation

Please cite the CoMaFT manuscript using the title and author names above. For the upstream implementation, cite AGFT.

```bibtex
@inproceedings{Cui_2026_CVPR,
  author    = {Cui, Yubo and Guan, Xianchao and Xiong, Zijun and Zhang, Zheng},
  title     = {AGFT: Alignment-Guided Fine-Tuning for Zero-Shot Adversarial Robustness of Vision-Language Models},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026},
  pages     = {22836--22846}
}
```

## License

The authors will specify the license for the CoMaFT-specific source. Obtain AGFT separately from its authors' repository.
