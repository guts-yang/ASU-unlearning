import torch
from core.losses import unit
from methods.base import KMethod, Prepared


def deltas(item, layer):
    plus = item['h_plus'][layer]
    return torch.stack([plus - v['h_minus'][layer] for v in item['variants']])


class DonorConsistencyGate(KMethod):
    METHOD_ID = 'K02'
    TITLE = 'Donor 一致性闸门'

    def prepare(self, ctx):
        out = Prepared(method_id=self.METHOD_ID)
        alpha = ctx['cfg']['method']['alpha']
        for item in ctx['cache']['items']:
            if len(item['variants']) < 2:
                continue
            for layer in ctx['layers']:
                rows = deltas(item, layer)
                mean = rows.mean(0)
                gate = (unit(rows) * unit(mean)).sum(-1).amin(0).clamp(0, 1)
                out.per_pair[item['index'], layer] = (item['h_plus'][layer] - alpha * gate[:, None] * unit(mean), gate)
        out.summary = {'targets': len(out.per_pair)}
        if not any(bool((w > 0).any()) for _, w in out.per_pair.values()):
            out.disable('no_multidonor_consensus')
        return out

    def loss(self, batch, prepared, cfg):
        terms = []
        for row in batch:
            for layer in cfg['layers']:
                key = row['item']['index'], layer
                if key in prepared.per_pair:
                    target, weight = prepared.per_pair[key]
                    out = row['plus']
                    s, e = out['enc']['answer_start'], out['enc']['answer_end']
                    span = out['hidden'][layer][s:e]
                    terms.append(((span - target.to(span)).square().sum(-1) * weight.to(span)).mean())
        if not terms:
            raise RuntimeError('no K02 targets in batch')
        return {'method_loss': torch.stack(terms).mean()}

    def diagnose(self, ctx, cache, prepared):
        return {'status': 'DESCRIPTIVE', **prepared.summary}

    def self_test(self):
        return {'ok': bool(torch.allclose(unit(torch.eye(2)), torch.eye(2)))}
