"""Assemble the ordered experiment fragments, retaining YAML anchors and legacy readers."""
import argparse
import copy
from functools import lru_cache
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
GROUPS = ('experiments', 'improvements', 'public', 'contrast', 'stemfix', 'stemguard')
# Keep section spacing and the byte representation consumed by existing launchers.
BLANK_AFTER = {'00_selection', '10_improvements', '21_distillation_variants',
               '40_quantization_pruning', '50_public'}


class MatrixLoader(yaml.SafeLoader):
    """Reject repeated explicit keys while allowing an explicit override of a merged default."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == 'tag:yaml.org,2002:merge':
                continue
            key = self.construct_object(key_node, deep=False)
            if key in seen:
                raise ValueError(f'Duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}')
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def entries(matrix):
    result = {}
    for group in GROUPS:
        for name, recipe in matrix.get(group, {}).items():
            if name in result:
                raise ValueError(f'Duplicate experiment {name!r} in {group}')
            result[name] = recipe
    return result


def compose(root=HERE):
    """Parse all fragments as one document so aliases may refer to earlier sections."""
    paths = sorted((root / 'experiments').glob('*.yaml'))
    if not paths:
        raise FileNotFoundError(f'No experiment fragments under {root / "experiments"}')
    return ''.join(p.read_text(encoding='utf-8').rstrip('\n') +
                   ('\n\n' if p.stem in BLANK_AFTER else '\n') for p in paths)


@lru_cache(maxsize=1)
def _parse(text):
    matrix = yaml.load(text, Loader=MatrixLoader)
    entries(matrix)  # IDs must be unambiguous even for callers selecting a single group.
    return matrix


def load(root=HERE):
    text = compose(root)
    if text != (root / 'experiments.yaml').read_text(encoding='utf-8'):
        raise ValueError('Experiment files disagree. Edit experiments/*.yaml, then run '
                         'python rtdetr_vs_yolo26/experiment_matrix.py --write')
    # Experiments are sometimes edited in place by callers. Never share the cached object.
    return copy.deepcopy(_parse(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true', help='refresh the legacy experiments.yaml snapshot')
    mode.add_argument('--check', action='store_true', help='validate consistency without writing')
    args = parser.parse_args()
    if args.write:
        text = compose(HERE)
        _parse(text)
        (HERE / 'experiments.yaml').write_bytes(text.encode('utf-8'))
    print(f'{len(entries(load(HERE)))} experiments verified')


if __name__ == '__main__':
    main()
