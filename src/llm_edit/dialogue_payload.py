"""Production dialogue snapshot, separate from the frozen semantic-v1 benchmark."""
import inspect
import json

from . import dialogue
from .colab_runtime import digest
from .prepare_colab import build_payload


def build_dialogue_payload(available_regions=None):
    payload, _ = build_payload()
    payload.pop('baselines')
    payload['prompt_version']=dialogue.PROMPT_VERSION
    payload['system_prompt']=dialogue.system_prompt(available_regions)
    payload['schema']=dialogue.DIALOGUE_SCHEMA
    payload['contract_source']+='\n'+ '\n'.join((
        'import re', 'BASE_DECODE=decode_semantic',
        'QUESTIONS='+repr(dialogue.QUESTIONS), 'DIALOGUE_SCHEMA='+repr(dialogue.DIALOGUE_SCHEMA),
        'QUESTION_MESSAGES='+repr(dialogue.QUESTION_MESSAGES),
        'REGION_PATTERNS='+repr(dialogue.REGION_PATTERNS),
        *(inspect.getsource(function) for function in (dialogue.mentioned_regions,dialogue.request_context,
            dialogue.request_regions,dialogue.prompt_for_request,dialogue.axis_hint,dialogue.messages_for_request,dialogue.decode_dialogue,dialogue.side_hint,dialogue.paired_number,
            dialogue.schema_for_request,dialogue.validate_for_request)), 'decode_semantic=decode_dialogue'))
    payload['integrity']={key:digest(value if isinstance(value,str) else json.dumps(value,sort_keys=True))
        for key,value in payload.items() if key not in ('integrity','runtime_sha256')}
    return payload
