"""Data preparation CLI only; model training/inference commands are not implemented."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    audit = sub.add_parser('audit-source', help='Read-only CCPD mirror inspection')
    audit.add_argument('--source', required=True, type=Path)
    audit.add_argument('--output', required=True, type=Path)
    audit.add_argument('--sample-size', type=int, default=200)
    audit.add_argument('--source-reference', default=None)
    audit.add_argument('--max-archive-members', type=int, default=None,
                       help='Optional scan prefix cap; default scans until enough Base samples or archive end')
    prepare = sub.add_parser('prepare-data', help='Export development bundles, not automatic G1 acceptance')
    prepare.add_argument('--source', required=True, type=Path, help='Extracted ccpd_base folder only')
    prepare.add_argument('--output', required=True, type=Path, help='New version directory; never overwrites')
    prepare.add_argument('--contract', type=Path, default=Path('docs/plan/data-contract.json'))
    prepare.add_argument('--train', type=int, default=5000)
    prepare.add_argument('--dev', type=int, default=500)
    prepare.add_argument('--test', type=int, default=500)
    prepare.add_argument('--pool-size', type=int, default=10000)
    prepare.add_argument('--source-reference', default='')
    prepare.add_argument('--source-version', default='')
    prepare.add_argument('--preview', action='store_true', help='Permit small synthetic smoke; not a real dataset release')
    args = parser.parse_args(argv)
    try:
        if args.command == 'audit-source':
            from .data.audit import inspect_source
            report = inspect_source(args.source, args.output, args.sample_size, args.source_reference,
                                    args.max_archive_members)
            print(json.dumps({k: v for k, v in report.items() if k != 'samples'}, ensure_ascii=True, indent=2))
            return 0 if report['filename_format_sample_pass'] else 2
        from .data.prepare import prepare_data
        report = prepare_data(args.source, args.output, args.contract,
                              {'train': args.train, 'dev': args.dev, 'test': args.test},
                              args.pool_size, args.preview, args.source_reference, args.source_version)
        print(json.dumps(report, ensure_ascii=True, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        parser.exit(2, f'{type(exc).__name__}: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
