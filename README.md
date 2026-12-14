# CoMaFT: Competitive margin fine-tuning for adversarially robust large-scale image classification with vision-language models

**Yixuan Chen¹ · Xiaolong Xu²**  
¹ School of Computer Science, Nanjing University of Posts and Telecommunications  
² The State Key Laboratory of Tibetan Intelligence, Nanjing University of Posts and Telecommunications

CoMaFT fine-tunes CLIP for robust image classification with a known class vocabulary and no image-level training labels. The clean teacher sets the scope of class competition. Within that set, the adversarial student's current margin deficits determine the optimization priority.

**Teacher-guided competitor selection (TGCS)** uses the teacher's top prediction as the anchor. It ranks the remaining classes by their conditional probabilities and selects the shortest prefix with at least 80% of the conditional mass. The anchor and competitor set stay fixed as the image is perturbed.

**Teacher-relative competitive risk (TRCR)** compares the teacher's clean anchor–competitor margins with the student's current margins on the perturbed image. It applies Softplus to each signed deficit and takes the maximum over the selected competitors. A conditional KL term, weighted by the teacher's total nonanchor probability, covers all nonanchor classes. Their sum guides both perturbation generation and updates to the student visual encoder.

<p align="center">
  <img src="./image/framework.png" alt="Overview of CoMaFT" width="100%">
</p>

## AGFT setup

This repository provides the [ViT-B/32 trainer](CoMaFT.py) and [training objective](comaft_core.py). Obtain the model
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

The ViT-B/32 trainer runs for 10 epochs (50,050 updates) on one CUDA device. It keeps the last partial batch, uses a batch size of 256 and saves the student visual weights to `final.pth`. Training uses two projected gradient steps with a random start, a radius of 1/255 and a step size of 1/255.

Start each run in a fresh output directory. To resume from `last.pt`, repeat the command with `--resume` in the same environment. The trainer checks the configuration and the SHA-256 hashes of both CoMaFT files and AGFT's `clip_model.py`, `clip_dataset.py` and `utils.py` against `identity.json`.

### Implementation guide

| Paper | Source |
|:------|:-------|
| Competitor selection, Eq. (6) | [`credible_support`](comaft_core.py#L9) |
| Competitive risk and weighted conditional KL, Eqs. (4), (5) and (7) | [`CoMaFTRisk.components`](comaft_core.py#L21) |
| Two projected ascent steps, Eq. (8) | [`pgd_training`](comaft_core.py#L46) |
| Student gradient computation, Eq. (8) | [`outer_update`](comaft_core.py#L61) |
| Optimizer step and checkpointing | [`train`](CoMaFT.py#L66) |

## Evaluation

AGFT's `main.py` loads the visual weights from `final.pth` into CLIP ViT-B/32. The command uses the default validation suite, including ImageNet. Set `--imagenet_root` to the prepared ImageNet root and `--root` to the directory for the other datasets.

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 main.py \
    --method AGFT --model ViT-B/32 --use_float --enable_amp \
    --root /path/to/datasets --imagenet_root /path/to/ILSVRC2012 \
    --save_dir ./outputs/comaft_seed0 --weight_path final.pth \
    --val_attack None
```

For PGD20, use `--val_attack PGD --val_eps 1/255 --val_alpha 1/255 --val_steps 20` in place of `--val_attack None`. AGFT's `--val_attack AA` selects its `rand` variant. The reported 50k result uses the separate standard FP32 suite (APGD-CE, APGD-T, FAB-T and Square Attack) described in the supplementary material.

## Main results

Accuracy (%) on all 50,000 ImageNet validation images for matched CLIP ViT-B/32 checkpoints (seed 0). Each model is attacked separately under an ℓ∞ budget of 1/255.

| Method | Clean | PGD20 | Standard AutoAttack |
|:-------|------:|------:|--------------------:|
| AGFT (reproduced) | 60.118 | 44.740 | 38.196 |
| CoMaFT | **61.324** | **50.574** | **46.754** |

Under standard AutoAttack, 4,730 images are classified correctly only by CoMaFT and 451 only by AGFT. The net gain of 4,279 images corresponds to **8.56 percentage points**. On the 28,719 images both models classify correctly before attack, robust accuracy rises from 66.45% to 80.56%.

On ImageNet, PGD20 gains over matched AGFT are **5.83 points on ViT-B/32** and **5.79 points on ViT-B/16**. The paper evaluates ViT-B/16 under standard AutoAttack on a fixed 1,000-image panel. Across 14 zero-shot transfer datasets, mean ViT-B/32 accuracy falls from 61.53% to 58.29% on clean images and from 46.62% to 46.00% under PGD20.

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
