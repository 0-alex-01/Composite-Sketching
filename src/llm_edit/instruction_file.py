"""Import one model decision without running an LLM or trusting numeric parameters."""
from dataclasses import dataclass
import json
from pathlib import Path

from .interpreter import validate_decision
from .semantic import decode_semantic


@dataclass(frozen=True)
class ImportedInstruction:
    decision: dict
    text: str | None = None
    model: dict | None = None


def read_instruction(path):
    path = Path(path)
    if path.stat().st_size > 1024*1024:
        raise ValueError('Anweisungsdatei zu groß; eine einzelne Anweisung exportieren.')
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError('Die Anweisungsdatei muss ein einzelnes JSON-Objekt enthalten.')
    if set(data) == {'action', 'intensity', 'selection'}:
        return ImportedInstruction(decode_semantic(json.dumps(data)))
    if set(data) == {'status', 'instruction', 'reason'}:
        return ImportedInstruction(validate_decision(data))
    fields = {'schema_version', 'type', 'text', 'model', 'decision', 'raw', 'created_utc'}
    if set(data) != fields or type(data['schema_version']) is not int or data['schema_version'] != 1:
        raise ValueError('Unbekanntes Anweisungsformat; einzelne Warping-Anweisung statt Benchmark-Bericht verwenden.')
    if data['type'] != 'warping_request':
        raise ValueError('Die Datei ist keine Warping-Anweisung.')
    if not isinstance(data['text'], str) or not data['text'].strip() or len(data['text']) > 4000:
        raise ValueError('Ungültiger Ursprungstext in der Anweisung.')
    if not isinstance(data['model'], dict) or not isinstance(data['model'].get('model'), str):
        raise ValueError('Modellherkunft fehlt in der Anweisung.')
    if not isinstance(data['created_utc'], str) or not data['created_utc']:
        raise ValueError('Erstellungszeit fehlt in der Anweisung.')
    decision = validate_decision(data['decision'])
    if decode_semantic(data['raw']) != decision:
        raise ValueError('Rohantwort und Bearbeitungsanweisung widersprechen sich.')
    return ImportedInstruction(decision, data['text'], data['model'])
