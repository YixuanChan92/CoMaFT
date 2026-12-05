"""Train CoMaFT on ImageNet."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import traceback

ROOT = Path(__file__).resolve().parent


class IndexedData:

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, row):
        image, label = self.data[row]
        return image, int(label), row


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imagenet-root', type=Path, required=True,
                        help='Prepared ImageNet ILSVRC2012 root')
    parser.add_argument('--clip-checkpoint', type=Path, required=True,
                        help='Path to the original OpenAI CLIP ViT-B-32.pt')
    parser.add_argument('--output-dir', type=Path,
                        help='Default: ../output/raw/new_training/comaft_seed<seed>')
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), default=0,
                        help='Training seed')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--resume', action='store_true', help='Resume from last.pt')
    return parser.parse_args()


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            value.update(part)
    return value.hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise RuntimeError('Existing run has a different identity: ' + str(path))
    else:
        atomic_json(path, value)


def train(args):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, DistributedSampler
    from timm.scheduler.cosine_lr import CosineLRScheduler
    import clip_model
    from utils import get_train_dataset
    from comaft_core import CoMaFTRisk, unit, pgd_training, outer_update

    args.imagenet_root = args.imagenet_root.resolve()
    args.clip_checkpoint = args.clip_checkpoint.resolve()
    out = (args.output_dir or ROOT.parent / ('output/raw/new_training/comaft_seed%d' % args.seed)).resolve()
    os.chdir(ROOT)
    if args.num_workers < 1:
        raise ValueError('num-workers must be at least 1 (persistent worker protocol)')
    if not args.device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('Formal training requires a CUDA GPU and the recorded PyTorch runtime')
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    if not args.clip_checkpoint.is_file():
        raise FileNotFoundError(args.clip_checkpoint)
    expected_clip_hash = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
    initial_hash = sha256(args.clip_checkpoint)
    if initial_hash != expected_clip_hash:
        raise RuntimeError('Expected the original OpenAI ViT-B/32 checkpoint SHA256, got ' + initial_hash)
    out.mkdir(parents=True, exist_ok=True)

    def seed_all():
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False

    seed_all()
    torch.set_num_threads(4)
    data = get_train_dataset('ImageNet', str(args.imagenet_root.parent), str(args.imagenet_root), 224)
    if len(data) != 1281167 or len(data.clip_prompts) != 1000:
        raise ValueError('The formal protocol requires all 1,281,167 ImageNet training images and 1,000 classes')

    sampler = DistributedSampler(data, num_replicas=1, rank=0, shuffle=True, seed=args.seed, drop_last=False)
    loader = DataLoader(IndexedData(data), batch_size=256, sampler=sampler,
                        num_workers=args.num_workers, pin_memory=True, drop_last=False,
                        persistent_workers=True, generator=torch.Generator().manual_seed(args.seed + 600000))
    batches, total = len(loader), 50050
    if batches != 5005:
        raise ValueError('Unexpected batch count')

    native_load = clip_model.load

    def load_local(name, requested_device='cpu'):
        if name != 'ViT-B/32':
            raise ValueError(name)
        return native_load(str(args.clip_checkpoint), requested_device)

    clip_model.load = load_local
    try:
        seed_all()
        model = clip_model.MyCLIP('ViT-B/32', device=str(device), use_float=True, dataset=data,
                                 method='AGFT', method_args={'AGFT': {'logit_scale': 180.0}})
    finally:
        clip_model.load = native_load
    model.set_mode('train')
    model.eval()
    texts = unit(model.text_features).detach()
    optimizer = torch.optim.SGD(model.get_optim_parameters(), lr=0.0004, momentum=0.9, weight_decay=0.0)
    scheduler = CosineLRScheduler(optimizer, t_initial=total, warmup_t=1000)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024.0, growth_interval=2000)
    config = dict(method='CoMaFT', model='ViT-B/32', coverage=0.80, relation_temperature=1.0,
                  student_scale=180.0, teacher_scale=72.0, epochs=10, total_steps=total,
                  batch_size=256, drop_last=False, lr=0.0004, momentum=0.9, weight_decay=0.0,
                  warmup_steps=1000, train_eps=1/255, train_alpha=1/255, train_attack_steps=2,
                  seed=args.seed, num_workers=args.num_workers, initial_weight_sha256=initial_hash,
                  imagenet_root=str(args.imagenet_root), samples=len(data), classes=len(texts))
    identity = {'config': config, 'source_sha256': {n: sha256(ROOT / n) for n in
                [Path(__file__).name, 'comaft_core.py', 'clip_model.py', 'clip_dataset.py', 'utils.py']}}
    freeze(out / 'identity.json', identity)
    freeze(out / 'manifest.json', {**identity, 'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(device), 'batches_per_epoch': batches,
        'prompts_sha256': hashlib.sha256(json.dumps(data.clip_prompts, ensure_ascii=False).encode('utf-8')).hexdigest(),
        'scope': 'CoMaFT training package',
        'teacher': 'Frozen CLIP on the clean crop'})
    state_path, last = out / 'state.json', out / 'last.pt'
    old = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
    if old.get('status') == 'TRAINED':
        if sha256(out / 'final.pth') != old['checkpoint_sha256']:
            raise RuntimeError('Completed checkpoint hash mismatch')
        print('ALREADY_TRAINED', flush=True)
        return
    if last.exists() and not args.resume:
        raise RuntimeError('Existing last.pt requires --resume')

    def save_torch(path, value):
        temporary = path.with_name(path.name + '.tmp')
        torch.save(value, temporary)
        os.replace(temporary, path)

    def visual_state():
        return {'modules': {'clip.visual': {n: v.detach().cpu() for n, v in model.clip.visual.state_dict().items()}},
                'params': {}}

    step = 0
    if args.resume and last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        if saved['identity'] != identity:
            raise RuntimeError('Resume identity mismatch; historical experiment resumes use their original trainer')
        model.load_state_dict_train(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        for values in optimizer.state.values():
            for key, value in values.items():
                if isinstance(value, torch.Tensor):
                    values[key] = value.to(device)
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        step = saved['step']
        torch.set_rng_state(saved['rng_cpu'])
        torch.cuda.set_rng_state(saved['rng_cuda'], device)
        np.random.set_state(saved['rng_numpy'])
        random.setstate(saved['rng_python'])

    def status(kind, **fields):
        value = dict(updated_unix=time.time(), status=kind, step=step, total_steps=total, **fields)
        atomic_json(state_path, value)
        return value

    def disk():
        free = shutil.disk_usage(out).free / 1024**3
        if free < 6.4:
            status('NEEDS_DISK_EXPANSION', free_gib=free, required_gib=6.4)
            raise OSError('Insufficient checkpoint space')

    def save_resume():
        disk()
        save_torch(last, {'identity': identity, 'model': visual_state(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(), 'step': step, 'rng_cpu': torch.get_rng_state(),
            'rng_cuda': torch.cuda.get_rng_state(device), 'rng_numpy': np.random.get_state(),
            'rng_python': random.getstate()})

    interval = started = time.monotonic()
    interval_step, loss_sum, count = step, 0.0, 0
    status('TRAINING', resumed=bool(step))
    try:
        with (out / 'training.jsonl').open('a', encoding='utf-8', buffering=1) as handle:
            for epoch in range(step // batches, 10):
                sampler.set_epoch(epoch)
                order = np.asarray(list(iter(sampler)), dtype=np.int64)
                if len(np.unique(order)) != len(data):
                    raise RuntimeError('Sampler did not cover ImageNet once')
                index_path = out / ('epoch_%02d_indices.npy' % (epoch + 1))
                if index_path.exists():
                    if not np.array_equal(np.load(index_path), order):
                        raise RuntimeError('Sampler order mismatch')
                else:
                    with index_path.open('wb') as index_file:
                        np.save(index_file, order)
                for batch_no, (images, _unused_labels, rows) in enumerate(loader):
                    current = epoch * batches + batch_no
                    if current < step:
                        continue
                    if current != step or not np.array_equal(rows.numpy(), order[batch_no*256:(batch_no+1)*256]):
                        raise RuntimeError('Batch order mismatch')
                    disk()
                    scheduler.step(step)
                    images = images.to(device, non_blocking=True)
                    model.set_mode('train')
                    model.eval()
                    with torch.no_grad(), torch.autocast('cuda'):
                        raw_teacher = model.encode_image_orig(model.preprocess(images))
                    teacher = unit(raw_teacher)[:, None, :]
                    risk = CoMaFTRisk(teacher, texts)
                    adversarial = pgd_training(model, images, risk, args.seed + step + 900000)
                    model.train()
                    loss, norm, metrics = outer_update(model, adversarial, risk, optimizer, scaler)
                    scaler.step(optimizer)
                    scaler.update()
                    step += 1
                    loss_sum += float(loss.detach())
                    count += 1
                    if step == 1 or step % 50 == 0 or step == total:
                        speed = (time.monotonic() - interval) / max(step - interval_step, 1)
                        record = dict(step=step, epoch=epoch+1, batch=batch_no+1, batch_samples=len(images),
                            loss=loss_sum/count, last_loss=float(loss.detach()), grad_norm=float(norm),
                            lr=optimizer.param_groups[0]['lr'], amp_scale=float(scaler.get_scale()),
                            seconds_per_update=speed, remaining_seconds_estimate=speed*(total-step),
                            peak_gpu_gib=torch.cuda.max_memory_allocated(device)/1024**3, **metrics)
                        line = json.dumps(record, allow_nan=False)
                        print(line, flush=True)
                        handle.write(line + '\n')
                        status('TRAINING', **{k:v for k,v in record.items() if k != 'step'})
                        interval, interval_step, loss_sum, count = time.monotonic(), step, 0.0, 0
                    if step % 1000 == 0 or step % batches == 0:
                        save_resume()
            weights = visual_state()
            if not all(torch.isfinite(v).all() for v in weights['modules']['clip.visual'].values()):
                raise FloatingPointError('Nonfinite final model')
            weights['comaft'] = {'identity': identity, 'step': step, 'epoch': 10, 'seed': args.seed}
            save_torch(out / 'final.pth', weights)
            status('TRAINED', checkpoint='final.pth', checkpoint_sha256=sha256(out / 'final.pth'),
                   training_seconds=time.monotonic()-started, completed_epochs=10)
    except Exception as error:
        previous = json.loads(state_path.read_text(encoding='utf-8'))
        kind = 'NEEDS_DISK_EXPANSION' if previous.get('status') == 'NEEDS_DISK_EXPANSION' else 'FAILED'
        status(kind, error=str(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    train(arguments())
