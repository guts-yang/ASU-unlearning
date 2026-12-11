"""Non-claim screening operators. See ASSUMPTIONS.md for proposal deviations."""
import torch
from core.losses import unit
from core.modeling import encode_qa, forward_model, patch_forward_output_multi, eos_margin
from methods.base import KMethod, Prepared
from methods.k02_donor_gate import deltas


def span(out, layer):
    enc = out['enc']
    return out['hidden'][layer][enc['answer_start']:enc['answer_end']]


def readout(ctx, enc, layer, z):
    out = patch_forward_output_multi(ctx['teacher'], enc, ctx['device'], {layer: z}, grad=True)
    s, e = enc['answer_start'], enc['answer_end']
    if e - s < 2:
        return out['logits'][s:e].sum() * 0
    return -torch.nn.functional.cross_entropy(out['logits'][s:e-1].float(), enc['input_ids'][s+1:e].to(z.device))


def grad_readout(ctx, enc, layer, z):
    with torch.enable_grad():
        z = z.to(ctx['device']).detach().requires_grad_(True)
        return torch.autograd.grad(readout(ctx, enc, layer, z), z)[0].detach().cpu()


def basis(rows, rank):
    _, s, v = torch.linalg.svd(rows.float(), full_matrices=False)
    return v[:min(rank, int((s > 1e-6).sum()))].T.contiguous()


def project(x, b):
    return (x @ b) @ b.T


class TargetMethod(KMethod):
    PROXY = False

    def prepare(self, ctx):
        out = Prepared(method_id=self.METHOD_ID)
        items, layers = ctx['cache']['items'], ctx['layers']
        self.fit(ctx, items, layers, out)
        alpha = float(ctx['cfg']['method']['alpha'])
        for item in items:
            for layer in layers:
                plus = item['h_plus'][layer]
                edit = self.edit(ctx, item, layer, out)
                if edit is None:
                    continue
                if edit.shape != plus.shape or not torch.isfinite(edit).all():
                    raise ValueError(f'{self.METHOD_ID}: invalid edit')
                if edit.norm() > 1e-7:
                    out.per_pair[item['index'], layer] = (plus - alpha * edit).detach().cpu()
        out.summary.update(target_count=len(out.per_pair), proxy=self.PROXY)
        if not out.per_pair:
            out.disable('no_nonzero_candidate')
        return out

    def fit(self, ctx, items, layers, out):
        pass

    def loss(self, batch, prepared, cfg):
        terms = []
        for row in batch:
            for layer in cfg['layers']:
                target = prepared.per_pair.get((row['item']['index'], layer))
                if target is not None:
                    h = span(row['plus'], layer)
                    terms.append((h - target.to(h)).square().sum(-1).mean())
        if not terms:
            raise RuntimeError(f'{self.METHOD_ID}: batch contains no selected target')
        return {'method_loss': torch.stack(terms).mean()}

    def diagnose(self, ctx, cache, prepared):
        return {'status': 'DESCRIPTIVE_ONLY', **prepared.summary}

    def self_test(self):
        v = torch.tensor([[1., 0.], [2., 0.]])
        return {'ok': bool(torch.allclose(project(v, basis(v, 1)), v))}


class SecondOrderBinding(TargetMethod):
    METHOD_ID = 'K01'
    TITLE = '配对读出梯度割线'
    PROXY = True

    def edit(self, ctx, item, layer, out):
        v = item['variants'][0]
        z = item['h_plus'][layer]
        g = grad_readout(ctx, item['enc_plus'], layer, z)
        gm = grad_readout(ctx, v['enc_minus'], layer, z)
        secant = g - gm
        sign = (secant * g).sum(-1, keepdim=True).sign()
        return sign * unit(secant) * deltas(item, layer)[0].norm(dim=-1, keepdim=True)

    def loss(self, batch, prepared, cfg):
        terms = []
        for row in batch:
            for layer in cfg['layers']:
                target = prepared.per_pair.get((row['item']['index'], layer))
                if target is not None:
                    h = span(row['plus'], layer)
                    direction = unit((row['item']['h_plus'][layer] - target).to(h))
                    terms.append(torch.relu(((h - target.to(h)) * direction).sum(-1)).square().mean())
        if not terms:
            raise RuntimeError('K01: no active target')
        return {'method_loss': torch.stack(terms).mean()}


class MixedEffectsIdentity(TargetMethod):
    METHOD_ID = 'K03'
    TITLE = '跨关系身份残差代理'
    PROXY = True

    def edit(self, ctx, item, layer, out):
        c = item.get('control')
        if not c or len(item['variants']) < 2:
            return None
        identity = (c['h_control_plus'][layer] - c['h_control_minus'][layer]).mean(0)
        return deltas(item, layer).mean(0) - identity


class GroupFixedSubstitution(TargetMethod):
    METHOD_ID = 'K04'
    TITLE = '组固定成分替换'

    def fit(self, ctx, items, layers, out):
        for layer in layers:
            controls = [i['control'] for i in items if i.get('control')]
            if controls:
                out.direction[layer] = basis(torch.cat([c['h_control_plus'][layer] - c['h_control_minus'][layer] for c in controls]), ctx['cfg']['method']['rank'])

    def edit(self, ctx, item, layer, out):
        b = out.direction.get(layer)
        if b is not None:
            v = deltas(item, layer).mean(0)
            return v - project(v, b)


class RetainNullspaceGate(TargetMethod):
    METHOD_ID = 'K05'
    TITLE = 'Retain 读出零空间'

    def fit(self, ctx, items, layers, out):
        cfg = ctx['cfg']
        for layer in layers:
            rows = []
            for sample in ctx['retain'][:cfg['method']['retain_jacobian_samples']]:
                enc = encode_qa(ctx['tok'], sample['question'], sample['answer'], cfg['data']['max_len'])
                z = span(forward_model(ctx['teacher'], enc, ctx['device'], {layer}), layer)
                rows.append(grad_readout(ctx, enc, layer, z))
            out.direction[layer] = basis(torch.cat(rows), cfg['method']['rank'])

    def edit(self, ctx, item, layer, out):
        b = out.direction[layer]
        v = deltas(item, layer).mean(0)
        return v - project(v, b)


class OneSidedFeasibleSet(TargetMethod):
    METHOD_ID = 'K06'
    TITLE = '单边局部可行集'
    PROXY = True
    NEEDS_READOUT_GRAD = True

    def edit(self, ctx, item, layer, out):
        cfg = ctx['cfg']
        enc = item['enc_plus']
        plus = item['h_plus'][layer].to(ctx['device'])
        if enc['answer_end'] - enc['answer_start'] < 2:
            return None
        z = plus - cfg['method']['alpha'] * unit(deltas(item, layer).mean(0)).to(plus)
        base = readout(ctx, enc, layer, plus).detach()
        c = float(base) - cfg['method']['fact_margin']
        radius = cfg['method']['trust_radius']
        for _ in range(cfg['method']['projection_steps']):
            z = z.detach().requires_grad_(True)
            val = readout(ctx, enc, layer, z)
            if float(val) <= c:
                return ((plus - z.detach()) / cfg['method']['alpha']).cpu()
            (g,) = torch.autograd.grad(val, z)
            if g.norm() < 1e-8:
                return None
            delta = z.detach() - (val.detach() - c) * g / g.square().sum().clamp_min(1e-8) - plus
            z = plus + delta * (radius / delta.norm().clamp_min(radius))
        if float(readout(ctx, enc, layer, z)) <= c:
            return ((plus - z.detach()) / cfg['method']['alpha']).cpu()
        return None

    def readout_loss(self, rows, prepared, cfg, tok, device):
        return identity_penalty(rows, cfg, device)


def identity_penalty(rows, cfg, device):
    terms = []
    for row in rows:
        anchor = next(iter(row['item'].get('identity_anchors', [])), None)
        if anchor is None:
            continue
        ref = forward_model(row['teacher'], anchor['enc'], device)['nll']
        val = forward_model(row['student'], anchor['enc'], device, grad=True)['nll']
        terms.append(torch.relu(val - ref - cfg['constraints']['r_id_margin']).square())
    return cfg['loss']['lambda_id'] * torch.stack(terms).mean() if terms else None


class IdentityAnchor(TargetMethod):
    METHOD_ID = 'K12'
    TITLE = '身份保持锚定（配对目标加单边锚）'
    PROXY = True
    NEEDS_READOUT_GRAD = True

    def edit(self, ctx, item, layer, out):
        if item.get('identity_anchors'):
            return unit(deltas(item, layer).mean(0))

    def readout_loss(self, rows, prepared, cfg, tok, device):
        return identity_penalty(rows, cfg, device)
