"""Import one model decision without running an LLM or trusting numeric parameters."""
from dataclasses import dataclass
import json
from pathlib import Path

from .interpreter import validate_decision
from .semantic import decode_semantic
from .dialogue import decode_dialogue


def decode_raw(content):
    data=json.loads(content)
    decision=decode_dialogue(content) if isinstance(data,dict) and 'question' in data else decode_semantic(content)
    if decision['status']=='help':
        raise ValueError('Eine Hilfeantwort ist keine Warping-Anweisung.')
    return decision


@dataclass(frozen=True)
class ImportedInstruction:
    decision: dict
    text: str | None = None
    model: dict | None = None
    reference_sha256: str | None = None


def read_instruction(path):
    path = Path(path)
    if path.stat().st_size > 1024*1024:
        raise ValueError('Anweisungsdatei zu groß; eine einzelne Anweisung exportieren.')
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError('Die Anweisungsdatei muss ein einzelnes JSON-Objekt enthalten.')
    if set(data) in ({'action','intensity','selection'},{'action','intensity','selection','question'},
                     {'action','intensity','selection','question','clarification'}):
        return ImportedInstruction(decode_raw(json.dumps(data)))
    if set(data) == {'status', 'instruction', 'reason'}:
        return ImportedInstruction(validate_decision(data))
    fields = {'schema_version', 'type', 'text', 'model', 'decision', 'raw', 'created_utc'}
    optional={'model_request','reference_sha256','reference_image','resolution_source'}
    if not fields<=set(data) or not set(data)<=fields|optional or type(data['schema_version']) is not int or data['schema_version'] != 1:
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
    if decode_raw(data['raw']) != decision:
        raise ValueError('Rohantwort und Bearbeitungsanweisung widersprechen sich.')
    reference=data.get('reference_sha256')
    if 'resolution_source' in data and data['resolution_source'] not in ('llm','dialogue_repeat'):
        raise ValueError('Unbekannte Herkunft der Anweisung.')
    if 'model_request' in data and (not isinstance(data['model_request'],str) or len(data['model_request'])>10000):
        raise ValueError('Ungültiger Dialogkontext in der Anweisung.')
    if 'reference_image' in data and not isinstance(data['reference_image'],str):
        raise ValueError('Ungültige Referenzbild-Metadaten.')
    if reference is not None and (not isinstance(reference,str) or len(reference)!=64 or any(c not in '0123456789abcdef' for c in reference)):
        raise ValueError('Ungültiger Referenzbild-Fingerabdruck.')
    return ImportedInstruction(decision, data['text'], data['model'], reference)
