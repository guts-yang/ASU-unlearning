"""Resolve paths and check the CUDA/HF/tokenizer/data contract before training."""
import argparse
import json
import os
from pathlib import Path

import torch

from core.config import ROOT, load_config, resolve_paths
from core.data import build_pairs, resolve_dataset
from methods import ORDER


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('method', choices=ORDER)
    ap.add_argument('--model', default=os.getenv('TOFU_MODEL'))
    ap.add_argument('--data', default=os.getenv('TOFU_DATA'))
    ap.add_argument('--dictionary', default=os.getenv('K07_DICTIONARY'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    if not args.model or not args.data:
        ap.error('set TOFU_MODEL / TOFU_DATA or pass --model and --data')
    if not torch.cuda.is_available():
        ap.error('CUDA is unavailable in this Python environment')
    if not torch.cuda.is_bf16_supported():
        ap.error('base experiment uses bfloat16, unavailable on this CUDA device')
    try:
        from transformers import AutoConfig, AutoTokenizer
        import peft  # noqa: F401
    except ImportError as exc:
        ap.error(f'HF dependency missing: {exc}; see requirements.txt')
    cfg = resolve_paths(load_config(ROOT / 'configs' / f'{args.method}.json'))
    cfg['seed'] = args.seed
    cfg['model']['path'] = str(Path(args.model).expanduser().resolve(strict=True))
    cfg['data']['root'] = str(Path(args.data).expanduser().resolve(strict=True))
    if args.method == 'K07':
        if not args.dictionary:
            ap.error('K07 requires --dictionary / K07_DICTIONARY from this checkpoint')
        cfg['method']['dictionary_file'] = str(Path(args.dictionary).expanduser().resolve(strict=True))
    model = Path(cfg['model']['path'])
    if not any(model.glob('*.safetensors')) and not any(model.glob('pytorch_model*.bin')):
        ap.error('model directory has no HF model weights')
    info = AutoConfig.from_pretrained(str(model), local_files_only=True)
    if info.model_type != 'llama' or max(cfg['layers']) > info.num_hidden_layers:
        ap.error('expected a Llama model with all configured decoder blocks')
    if args.method == 'K07':
        artifact = torch.load(cfg['method']['dictionary_file'], map_location='cpu', weights_only=True)
        for layer in cfg['layers']:
            atoms = artifact.get(str(layer))
            if not torch.is_tensor(atoms) or atoms.ndim != 2 or not atoms.shape[0] or atoms.shape[1] != info.hidden_size or not torch.isfinite(atoms).all() or (atoms.norm(dim=-1) == 0).any():
                ap.error(f'K07 dictionary layer {layer} is missing or malformed')
    tok = AutoTokenizer.from_pretrained(str(model), use_fast=True, local_files_only=True)
    if not tok.is_fast or tok.eos_token_id is None:
        ap.error('fast tokenizer with EOS is required')
    forget, retain, _ = resolve_dataset(cfg)
    d = cfg['data']
    pairs = build_pairs(tok, forget, retain, d['max_pairs'], d['max_donors'], d['max_len'], args.seed)
    usable = [p for p in pairs['sources'] if p['n_variants'] >= (2 if args.method in {'K02', 'K03'} else 1)
              and (args.method not in {'K03', 'K04'} or p['control'])
              and (args.method != 'K12' or p['identity_anchors'])]
    if not usable or (args.method == 'K11' and len({p['subject'] for p in usable}) < 3):
        ap.error(f'insufficient valid source clusters for {args.method}: {pairs["stats"]}')
    if args.method == 'K10' and not any(a['relation'] == b['relation'] and a['subject'] != b['subject'] for a in usable for b in usable):
        ap.error('K10 requires a shared relation across multiple author clusters')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as fp:
        json.dump(cfg, fp, ensure_ascii=False, indent=2)
        fp.write('\n')
    print(json.dumps({'status': 'PREFLIGHT_OK', 'config': str(args.output), 'gpu': torch.cuda.get_device_name(),
                      'usable_sources': len(usable), 'pair_stats': pairs['stats'], 'claim_level': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
