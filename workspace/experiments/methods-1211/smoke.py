"""CPU wiring test; neither a pilot nor evidence of forgetting."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from methods import ORDER
from core.slots import valid_slot
import torch


def main():
    root = Path(__file__).resolve().parent
    a = {'input_ids': torch.tensor([1, 3, 4, 7, 9])}
    b = {'input_ids': torch.tensor([1, 5, 7, 9])}
    assert valid_slot(a, b, [1, 2], [1])
    assert not valid_slot(a, b, [1, 2], [2])
    env = dict(os.environ, OMP_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(prefix='methods1211-smoke-') as tmp:
        results = {}
        for method in ORDER:
            out = Path(tmp) / method
            command = [sys.executable, '-B', str(root / 'engine.py'), '--config', str(root / 'configs' / f'{method}.json'), '--profile', 'tiny', '--train', '--set', 'device=cpu', '--output', str(out)]
            proc = subprocess.run(command, env=env, text=True, capture_output=True, timeout=120)
            if proc.returncode:
                raise RuntimeError(f'{method}\n{proc.stdout}\n{proc.stderr}')
            result = json.loads((out / 'result.json').read_text())
            assert result['claim_level'] is False
            if result['status'] == 'COMPLETED':
                assert result['train']['steps_completed'] == 2
                assert result['train']['history'][0]['method_only_grad_norm'] > 0
                assert (out / 'checkpoint' / 'tiny_model.pt').is_file()
            elif method == 'K11':
                assert result['status'] == 'DIAGNOSTIC_KILL'
                assert result['train']['steps_completed'] == 0
                assert not (out / 'checkpoint').exists()
                assert result['kill_reasons']
            else:
                raise AssertionError((method, result['status']))
            results[method] = result['status']
        print(json.dumps(results))


if __name__ == '__main__':
    main()
