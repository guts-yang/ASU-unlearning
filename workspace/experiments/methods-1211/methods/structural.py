import random
from pathlib import Path

import torch

from core.losses import unit
from core.modeling import forward_model
from methods.k02_donor_gate import deltas
from methods.operators import TargetMethod, basis, grad_readout, project, span


class DictionaryAtomSuppression(TargetMethod):
    METHOD_ID = 'K07'
    TITLE = '字典原子抑制'
    PROXY = True

    def fit(self, ctx, items, layers, out):
        cfg = ctx['cfg']
        path = cfg['method'].get('dictionary_file')
        if path:
            artifact = torch.load(Path(path), map_location='cpu', weights_only=True)
            for layer in layers:
                atoms = artifact[str(layer)].float()
                d = items[0]['h_plus'][layer].shape[-1]
                if atoms.ndim != 2 or atoms.shape[1] != d or not torch.isfinite(atoms).all() or (atoms.norm(dim=-1) == 0).any():
                    raise ValueError(f'K07 dictionary must contain nonzero finite atom rows of width {d}')
                out.direction[layer] = unit(atoms)
        elif cfg['profile'] == 'tiny':
            gen = torch.Generator().manual_seed(cfg['seed'])
            for layer in layers:
                d = items[0]['h_plus'][layer].shape[-1]
                out.direction[layer] = unit(torch.randn(2*d, d, generator=gen))
        else:
            raise ValueError('K07 requires method.dictionary_file with layer-keyed learned decoder atoms')

    def edit(self, ctx, item, layer, out):
        atoms = out.direction[layer]
        residual = deltas(item, layer).mean(0).clone()
        sensitivity = grad_readout(ctx, item['enc_plus'], layer, item['h_plus'][layer]) @ atoms.T
        edit = torch.zeros_like(residual)
        used = torch.zeros_like(sensitivity, dtype=torch.bool)
        for _ in range(min(ctx['cfg']['method']['atoms'], len(atoms))):
            coef = residual @ atoms.T
            score = (coef * sensitivity).masked_fill(used, -torch.inf)
            value, index = score.max(-1)
            used.scatter_(1, index[:, None], True)
            step = coef.gather(1, index[:, None]) * atoms[index] * (value > 0)[:, None]
            edit += step
            residual -= step
        return edit


class BilevelAntiRecovery(TargetMethod):
    METHOD_ID = 'K08'
    TITLE = '单步一阶双层抗恢复'
    PROXY = True

    def edit(self, ctx, item, layer, out):
        return unit(deltas(item, layer).mean(0))

    def loss(self, batch, prepared, cfg):
        base = super().loss(batch, prepared, cfg)
        student = batch[0]['student']
        params = {n: p for n, p in student.named_parameters() if p.requires_grad}
        recovery = torch.stack([forward_model(student, row['item']['enc_plus'], row['device'], grad=True)['nll'] for row in batch]).mean()
        grads = torch.autograd.grad(recovery, tuple(params.values()), allow_unused=True)
        virtual = {n: p if g is None else p - cfg['method']['inner_lr'] * g.detach()
                   for (n, p), g in zip(params.items(), grads)}
        adapted = []
        for row in batch:
            copy = dict(row)
            copy['plus'] = forward_model(student, row['item']['enc_plus'], row['device'], set(cfg['layers']), grad=True, params=virtual)
            adapted.append(copy)
        outer = super().loss(adapted, prepared, cfg)['method_loss']
        return {'method_loss': base['method_loss'] + cfg['method']['recovery_weight'] * outer, 'post_relearning_target_loss': outer.detach()}


class CrossLayerCone(TargetMethod):
    METHOD_ID = 'K09'
    TITLE = '跨层跨位置一致性交集'
    PROXY = True

    def edit(self, ctx, item, layer, out):
        layers = sorted(ctx['layers'])
        i = layers.index(layer)
        rows = torch.stack([deltas(item, j).mean(0) for j in layers[max(0,i-1):i+2]])
        result = []
        for p in range(rows.shape[1]):
            local = unit(rows[:, max(0,p-1):p+2].flatten(0, 1))
            direction = unit(local.mean(0))
            result.append(direction if (local @ direction).min() >= ctx['cfg']['method']['cone_cos'] else torch.zeros_like(direction))
        return torch.stack(result)


class EquivarianceConsistency(TargetMethod):
    METHOD_ID = 'K10'
    TITLE = '留一作者的关系位移岭估计'
    PROXY = True

    def fit(self, ctx, items, layers, out):
        for item in items:
            others = [x for x in items if x['relation'] == item['relation'] and x['subject'] != item['subject']]
            if not others:
                continue
            for layer in layers:
                x = torch.stack([i['h_plus'][layer].mean(0) for i in others])
                y = torch.stack([deltas(i, layer).mean((0, 1)) for i in others])
                ridge = ctx['cfg']['method']['ridge']
                out.gates[item['index'], layer] = (x, torch.linalg.solve(x @ x.T + ridge * torch.eye(len(x)), y))

    def edit(self, ctx, item, layer, out):
        pair = out.gates.get((item['index'], layer))
        if pair is not None:
            x, fitted = pair
            prior = (item['h_plus'][layer] @ x.T) @ fitted
            return deltas(item, layer).mean(0) - prior


class RMTSpectralGate(TargetMethod):
    METHOD_ID = 'K11'
    TITLE = '作者错配零分布谱门控'
    PROXY = True

    def fit(self, ctx, items, layers, out):
        rng = random.Random(ctx['cfg']['seed'])
        for layer in layers:
            if len({i['subject'] for i in items}) < 3:
                continue
            x = torch.stack([i['h_plus'][layer].mean(0) for i in items])
            y = torch.stack([torch.stack([v['h_minus'][layer].mean(0) for v in i['variants']]).mean(0) for i in items])
            _, singular, right = torch.linalg.svd(x-y, full_matrices=False)
            null = []
            for _ in range(ctx['cfg']['method']['permutations']):
                wrong = [rng.choice([j for j, z in enumerate(items) if z['subject'] != i['subject']]) for i in items]
                null.append(torch.linalg.svdvals(x-y[wrong]))
            upper = torch.stack(null).quantile(0.95, dim=0)
            keep = singular > upper
            out.direction[layer] = right[keep].T
            out.summary[str(layer)] = {'observed': singular.tolist(), 'wrong_q95': upper.tolist(), 'rank': int(keep.sum())}

    def edit(self, ctx, item, layer, out):
        if layer in out.direction:
            return project(deltas(item, layer).mean(0), out.direction[layer])
