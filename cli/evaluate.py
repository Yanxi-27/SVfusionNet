"""Benchmark VCFs using native Truvari 5.4.0 matching and filtering defaults."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['truth', 'prediction', 'reference', 'output']:
        parser.add_argument('--' + name, required=True)
    for name in ['bed', 'base-sample', 'call-sample']:
        parser.add_argument('--' + name)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    installed = version('truvari')
    if installed != '5.4.0':
        parser.error('Install Truvari 5.4.0 in the active Python environment.')
    executable = Path(sys.executable).absolute().parent / 'truvari'
    if not executable.is_file():
        parser.error('The active environment has no truvari executable.')
    for name in ['truth', 'prediction', 'reference', 'bed']:
        value = getattr(args, name)
        if value and not Path(value).is_file():
            parser.error('Input does not exist: ' + value)
    if Path(args.output).exists():
        parser.error('Use a new benchmark output directory.')
    command = [str(executable), 'bench', '-b', args.truth, '-c', args.prediction,
               '-f', args.reference, '-o', args.output]
    for name, flag in [('bed', '--includebed'), ('base_sample', '--bSample'),
                       ('call_sample', '--cSample')]:
        value = getattr(args, name)
        if value is not None:
            command.extend([flag, value])
    print(json.dumps({'software': 'Truvari', 'version': installed,
                      'command': command, 'native_defaults': True,
                      'dry_run': args.dry_run}), flush=True)
    if not args.dry_run:
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
