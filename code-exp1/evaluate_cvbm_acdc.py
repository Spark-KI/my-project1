"""Evaluate ABD checkpoints using the unchanged CVBM volume evaluator."""
import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import SimpleITK as sitk
import torch
from medpy import metric
from scipy.ndimage import zoom

from networks.net_factory import BCP_net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-root', type=Path, default=Path('/root/ABD/model/code-exp1/BCP'))
    parser.add_argument('--root-path', type=Path, default=Path('/root/ACDC'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = Path('/root/CVBM/test_ACDC.py')
    # Execute the two original functions unchanged, avoiding CVBM model imports
    # and its hardcoded checkpoint/output-directory handling.
    tree = ast.parse(source.read_text())
    names = {'calculate_metric_percase', 'test_single_volume'}
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == 2
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), globals())
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root = args.root_path
    cases = sorted(item.replace('\n', '').split('.')[0]
                   for item in (root / 'test.list').read_text().splitlines(True))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    report = {
        'evaluator': str(source),
        'evaluator_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'root_path': str(root), 'cases': cases, 'input_size': [256, 256],
        'metric_order': ['dice', 'jaccard', 'hd95', 'asd'],
        'class_order': [1, 2, 3], 'results': [],
    }
    net = BCP_net(in_chns=1, class_num=4)
    experiments = sorted(path for path in args.checkpoint_root.iterdir() if path.is_dir())
    assert any(args.checkpoint_root.rglob('*best*.pth')), 'No best checkpoints found'
    for experiment_path in experiments:
        experiment = experiment_path.name
        for checkpoint in sorted(experiment_path.rglob('*best*.pth')):
            model_id = checkpoint.parent.name + '/' + checkpoint.stem
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            net.load_state_dict(state.get('net', state), strict=True)
            net.eval()
            per_case = []
            print(f'START {experiment} model{model_id}: {len(cases)} cases', flush=True)
            for index, case in enumerate(cases, 1):
                values = np.asarray(test_single_volume(case, net, str(output) + '/', SimpleNamespace(root_path=str(root))))
                per_case.append({'case': case, 'metrics': values.tolist()})
                print(f'  {index}/{len(cases)} {case} mean_dice={values[:, 0].mean():.6f}', flush=True)
            class_mean = np.mean([row['metrics'] for row in per_case], axis=0)
            result = {
                'experiment': experiment, 'model': model_id,
                'checkpoint': str(checkpoint),
                'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                'class_mean': class_mean.tolist(), 'mean': class_mean.mean(axis=0).tolist(),
                'per_case': per_case,
            }
            report['results'].append(result)
            (output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
            print(f'RESULT {experiment} model{model_id}: {result["mean"]}', flush=True)
    print('DONE ' + str(output / 'results.json'), flush=True)


if __name__ == '__main__':
    main()
