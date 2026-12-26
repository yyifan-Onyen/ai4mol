#!/usr/bin/env python3
"""Build the offline paper walkthrough from its template and verified figure assets."""
import argparse
import base64
import json
import re
from pathlib import Path

from ligand_opt.benchmark_download import DATA_ROOT


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument('--sources', type=Path, default=DATA_ROOT / 'datasets/paper_workflow_review')
    parser.add_argument('--output', type=Path, default=root / 'docs/report/NVIDIA-Anthropic-Protein-Design.html')
    args = parser.parse_args()
    page = (root / 'scripts/report_templates/binder_papers.html').read_text()
    def asset(match):
        path = args.sources / 'prepared' / (match.group(1) + '.webp')
        return 'data:image/webp;base64,' + base64.b64encode(path.read_bytes()).decode()
    page = re.sub(r'\{\{asset:([a-z0-9-]+)\}\}', asset, page)
    font = base64.b64encode((args.sources / 'prepared/binder-review-font.woff2').read_bytes()).decode()
    face = '@font-face{font-family:"Binder Review Sans";font-style:normal;font-weight:100 900;font-display:swap;src:url(data:font/woff2;base64,' + font + ') format("woff2")}body{font-family:"Binder Review Sans",sans-serif}'
    page = page.replace('</style>', face + '\n</style>')
    license_text = (args.sources / 'source/font-OFL.txt').read_text()
    page = page.replace('</head>', '<script type="application/json" id="fontLicense">' + json.dumps({'font': 'Noto Sans SC subset, renamed Binder Review Sans', 'license': license_text}, ensure_ascii=False).replace('<', '\\u003c') + '</script>\n</head>')
    manifest = json.loads((args.sources / 'source/sources.json').read_text())
    page = page.replace('{{source_manifest}}', json.dumps(manifest, ensure_ascii=False).replace('<', '\\u003c'))
    if re.search(r'\{\{(?:asset:|source_manifest)', page):
        raise RuntimeError('Unresolved template token')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page)
    print(f'Built {args.output} ({args.output.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
