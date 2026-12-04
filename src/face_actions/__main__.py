"""Inspect an action without any LLM or image mutation."""
import argparse
import json
from pathlib import Path
from .contract import schema,decode_semantic
from .plans import plan_for

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--json',type=Path)
parser.add_argument('--schema',action='store_true')
args=parser.parse_args()
if args.schema:value=schema()
elif args.json:
    if args.json.stat().st_size>20000:parser.error('Eine einzelne JSON-Anweisung bis 20 KB angeben.')
    value=plan_for(decode_semantic(args.json.read_text(encoding='utf-8-sig')))
else:parser.error('--json DATEI oder --schema angeben.')
print(json.dumps(value,ensure_ascii=False,indent=2))
