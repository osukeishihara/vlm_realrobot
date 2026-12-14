#!/usr/bin/env python3
"""Replay PNGs against an already running llama-server with the exact T3 request."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

from t3_client import DEFAULT_CONFIG, INVALID, infer, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path,
                        default=DEFAULT_CONFIG.parent.parent / 'images/manifest.csv')
    parser.add_argument('--url')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    config = load_config()
    with args.manifest.open(newline='') as manifest:
        images = [(row, (args.manifest.parent / row['image_file']).read_bytes())
                  for row in csv.DictReader(manifest)]
    for row, png in images:
        if hashlib.sha256(png).hexdigest() != row['sha256']:
            raise ValueError('Unexpected image hash: ' + row['image_file'])
    valid = True
    with args.output.open('x', encoding='utf-8') as output:
        for repeat in range(1, args.repeats + 1):
            for row, png in images:
                started = time.monotonic()
                result = {}
                error = ''
                try:
                    answer, result = infer(png, config, args.url or config['url'])
                except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
                    answer, error = INVALID, str(exc)
                valid &= answer != INVALID
                output.write(json.dumps(dict(condition=row['condition'], image=row['image_file'],
                            repeat=repeat, answer=answer, elapsed_s=time.monotonic()-started,
                            error=error, response=result), ensure_ascii=False) + '\n')
    return 0 if valid else 1


if __name__ == '__main__':
    raise SystemExit(main())
