"""Production dialogue, side constraints and iterative image-reference contracts."""
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.edit_demo.session import EditSession
from src.llm_edit.dialogue import DialogueState, decode_dialogue, schema_for_request, side_hint
from src.llm_edit.dialogue_payload import build_dialogue_payload
from src.llm_edit.colab_runtime import contract_for
from src.llm_edit.instruction_file import read_instruction
from src.llm_edit.apply_instruction import apply_instruction
from src.warping.common.editor import fingerprint
from tests.test_edit_demo import Detector, REGION, picture


def reply(action='nose.width.decrease', intensity='small', selection='all', question='none'):
    raw=json.dumps(dict(action=action,intensity=intensity,selection=selection,question=question))
    return decode_dialogue(raw),dict(raw=raw)


class ScriptedEngine:
    metadata=dict(model='controlled-dialogue-test',prompt_version='dialogue-v1-image-sides')
    def __init__(self,*replies):self.replies=list(replies);self.requests=[]
    def interpret(self,text):
        self.requests.append(json.loads(text))
        result=self.replies.pop(0)
        if isinstance(result,Exception):raise result
        return result


class DialogueTests(unittest.TestCase):
    def test_reusing_loaded_weights_upgrades_runtime_without_reloading_model(self):
        from types import SimpleNamespace
        from src.llm_edit.colab_runtime import MODEL_ID,MODEL_REVISION,ColabInterpreter,reuse_loaded_interpreter
        previous=SimpleNamespace(model=object(),tokenizer=object(),tokenizer_data=object(),
            metadata=dict(model=MODEL_ID,model_revision=MODEL_REVISION))
        with patch.object(ColabInterpreter,'load',side_effect=AssertionError('No second GPU load')):
            current=reuse_loaded_interpreter(previous,build_dialogue_payload())
        self.assertIsInstance(current,ColabInterpreter)
        self.assertIs(current.model,previous.model)
        self.assertIs(current.tokenizer_data,previous.tokenizer_data)
        self.assertTrue(hasattr(current.contract,'schema_for_request'))
        self.assertEqual(current.dialogue_protocol,'face-dialogue-v1')

    def test_explicit_sides_constrain_the_grammar_not_the_decision_after_generation(self):
        for text,expected in [('Das rechte Auge leicht größer','image-right'),
                              ('Das bildrechte Auge größer','image-right'),
                              ('Das linke Auge kleiner','image-left'),
                              ('Die bildlinke Augenbraue höher','image-left'),
                              ('Das rechte Auge nach links verschieben','image-right')]:
            schema=schema_for_request(DialogueState().request(text))
            self.assertEqual(schema['properties']['selection']['enum'],[expected])
            self.assertNotIn('clarify.ambiguous_side',schema['properties']['action']['enum'])
        for text in ('Das Auge nach rechts verschieben','Beide Augen größer',
                     'Aus Sicht der Person das rechte Auge größer','Rechtes und linkes Auge größer'):
            self.assertIsNone(side_hint(DialogueState().request(text)),text)

    def test_pending_side_reply_retains_wish_and_intensity(self):
        state=DialogueState()
        decision,details=reply('clarify.ambiguous_side',question='side')
        state.observe('Das Auge deutlich größer',decision,details['raw'])
        context=json.loads(state.request('bildrechts'))
        self.assertEqual(context['pending'][0]['text'],'Das Auge deutlich größer')
        self.assertEqual(side_hint(json.dumps(context)),'image-right')
        self.assertEqual(context['request'],'bildrechts')
        context['pending'][-1]['question']='axis'
        self.assertIsNone(side_hint(json.dumps(context)))

    def test_frozen_contract_and_dialogue_contract_are_separate(self):
        from src.llm_edit.prepare_colab import build_payload
        frozen,_=build_payload()
        payload=build_dialogue_payload()
        frozen_contract=contract_for(frozen)
        current=contract_for(payload)
        raw=reply()[1]['raw']
        self.assertEqual(current.decode_semantic(raw),decode_dialogue(raw))
        with self.assertRaises(ValueError):frozen_contract.decode_semantic(raw)
        self.assertEqual(current.schema_for_request('Das rechte Auge größer')['properties']['selection']['enum'],['image-right'])
        self.assertEqual(frozen['prompt_version'],'semantic-v1')

    def test_inconsistent_question_cannot_trigger_an_edit(self):
        with self.assertRaises(ValueError):reply(question='axis')
        with self.assertRaises(ValueError):reply('clarify.ambiguous_side',question='none')

    def test_axis_answer_and_repeated_edit_use_current_pixels_and_fresh_landmarks(self):
        engine=ScriptedEngine(reply('clarify.ambiguous',question='axis'),reply(),reply())
        with tempfile.TemporaryDirectory() as folder,patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})):
            original,data=picture();session=EditSession(engine,folder,detector_factory=Detector,dialogue=True,iterative=True)
            session.set_image(data)
            clarification=session.apply('Nase schmaler')
            self.assertEqual(clarification['status'],'clarify')
            self.assertTrue(session.dialogue.pending)
            self.assertEqual(session.revision,0)
            first=session.apply('Horizontal')
            self.assertEqual(engine.requests[1]['pending'][0]['text'],'Nase schmaler')
            self.assertTrue(first['can_undo'])
            self.assertFalse(session.dialogue.pending)
            second=session.apply('Noch etwas schmaler')
            self.assertEqual(engine.requests[2]['last_edit']['instruction']['operation'],'width')
            with Image.open(first['result']) as one,Image.open(Path(second['folder'])/'original.png') as reference:
                self.assertEqual(fingerprint(one),fingerprint(reference))
            self.assertEqual(fingerprint(session.original),fingerprint(original))
            self.assertEqual(session.revision,2)
            self.assertIsNone(session._recipes)
            with Image.open(first['result']) as image:
                self.assertNotEqual(fingerprint(image),fingerprint(session.current))
            exported=read_instruction(Path(second['folder'])/'llm_request.json')
            with self.assertRaisesRegex(ValueError,'Bearbeitungsstand'):
                apply_instruction(exported,session.image_path)

    def test_undo_reset_and_cancel_do_not_run_the_model(self):
        engine=ScriptedEngine(reply(),reply(),reply('clarify.ambiguous_side',question='side'))
        with tempfile.TemporaryDirectory() as folder,patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})):
            original,data=picture();session=EditSession(engine,folder,detector_factory=Detector,dialogue=True,iterative=True)
            session.set_image(data)
            first=session.apply('Nase schmaler');session.apply('Noch etwas schmaler')
            session.apply('Das Auge größer')
            session.apply('/cancel')
            self.assertFalse(session.dialogue.pending)
            undone=session.apply('/undo')
            with Image.open(first['result']) as image:self.assertEqual(fingerprint(image),fingerprint(session.current))
            self.assertTrue(undone['can_undo'])
            reset=session.apply('/reset')
            self.assertEqual(fingerprint(session.current),fingerprint(original))
            self.assertFalse(reset['can_undo']);self.assertIsNone(session.dialogue.last_edit)
            self.assertEqual(len(engine.requests),3)
            self.assertIsNone(session.last_edit)

    def test_warp_failure_never_commits_a_turn_or_changes_reference(self):
        engine=ScriptedEngine(reply())
        with tempfile.TemporaryDirectory() as folder,patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})):
            image,data=picture();session=EditSession(engine,folder,detector_factory=Detector,dialogue=True,iterative=True)
            session.set_image(data)
            with patch('src.edit_demo.session.execute',side_effect=ValueError('controlled warp failure')):
                with self.assertRaisesRegex(ValueError,'controlled warp failure'):session.apply('Nase schmaler')
            self.assertEqual(fingerprint(image),fingerprint(session.current))
            self.assertEqual(session.revision,0);self.assertIsNone(session.dialogue.last_edit)
            self.assertFalse(session.dialogue.messages)

    def test_new_image_clears_pending_and_previous_edit(self):
        engine=ScriptedEngine(reply('clarify.ambiguous_side',question='side'))
        with tempfile.TemporaryDirectory() as folder:
            session=EditSession(engine,folder,dialogue=True,iterative=True)
            session.set_image(picture()[1]);session.apply('Das Auge größer')
            self.assertTrue(session.dialogue.pending)
            session.set_image(picture()[1])
            self.assertFalse(session.dialogue.pending);self.assertIsNone(session.dialogue.last_edit)
            self.assertEqual(session.revision,0)


if __name__=='__main__':unittest.main()
