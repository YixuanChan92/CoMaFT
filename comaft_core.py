import torch
import torch.nn.functional as F


def unit(value):
    return F.normalize(value.float(), dim=-1, eps=1e-12)


def credible_support(probability):
    values, order = probability.detach().sort(-1, descending=True)
    chosen = (values.cumsum(-1) - values < 0.80) & (values > 0)
    return torch.zeros_like(chosen).scatter_(-1, order, chosen)


class CoMaFTRisk:

    def __init__(self, teacher_features, texts):
        self.teacher = (72.0 * (unit(teacher_features)[:, :1] @ unit(texts).T))[:, 0].detach().float()
        self.anchor = self.teacher.argmax(-1)

    def components(self, logits):
        logits = logits.float()
        teacher = self.teacher
        rows = torch.arange(len(logits), device=logits.device)
        outside = torch.ones_like(teacher, dtype=torch.bool)
        outside[rows, self.anchor] = False
        negative = teacher.masked_fill(~outside, -1e4)
        selected = credible_support(negative.softmax(-1))
        teacher_margin = teacher[rows, self.anchor, None] - teacher
        student_margin = logits[rows, self.anchor, None] - logits
        relation = F.softplus(teacher_margin - student_margin).masked_fill(~selected, -torch.inf).amax(-1)
        teacher_logp = negative.log_softmax(-1)
        student_logp = logits.masked_fill(~outside, -1e4).log_softmax(-1)
        conditional_kl = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(-1)
        nonanchor = (1 - teacher.softmax(-1)[rows, self.anchor]) * conditional_kl
        return relation + nonanchor, relation, nonanchor, selected


def forward_features(model, images, full_precision=False):
    with torch.autocast('cuda', enabled=images.is_cuda and not full_precision):
        raw = model.encode_image(model.preprocess(images))
        logits = model.cos_sim(raw, model.text_features, 180.0)
    return logits, unit(raw)


def pgd_training(model, images, risk, seed):
    generator = torch.Generator(device=images.device).manual_seed(int(seed))
    eps = alpha = 1 / 255
    adv = (images.detach() + torch.empty_like(images).uniform_(-eps, eps, generator=generator)).clamp(0, 1)
    for _ in range(2):
        adv = adv.detach().requires_grad_(True)
        logits, _ = forward_features(model, adv)
        value = risk.components(logits)[0].mean()
        gradient, = torch.autograd.grad(value, adv, only_inputs=True)
        if not torch.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite CoMaFT attack gradient')
        adv = (adv.detach() + alpha * gradient.sign()).maximum(images - eps).minimum(images + eps).clamp(0, 1)
    return adv.detach()


def outer_update(model, images, risk, optimizer, scaler):
    for attempt in range(5):
        optimizer.zero_grad(set_to_none=True)
        full_precision = attempt == 4
        logits, _ = forward_features(model, images, full_precision)
        total, relation, nonanchor, selected = risk.components(logits)
        loss = total.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite CoMaFT outer loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        try:
            norm = torch.nn.utils.clip_grad_norm_(model.get_optim_parameters(), float('inf'),
                                                 error_if_nonfinite=True, foreach=True)
            return loss, norm, {
                'AMP_retry_count': attempt, 'outer_FP32_fallback': full_precision,
                'relation': float(relation.detach().mean()),
                'weighted_conditional_KL': float(nonanchor.detach().mean()),
                'support_count': float(selected.sum(-1).float().mean()),
            }
        except RuntimeError as error:
            if 'non-finite' not in str(error) or full_precision:
                raise
            scaler.update(new_scale=max(float(scaler.get_scale()) * 0.5, 1.0))
    raise FloatingPointError('CoMaFT gradient remained nonfinite')
