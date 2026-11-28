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
from src.llm_edit.dialogue import (PROMPT_VERSION, DialogueState, decode_dialogue, schema_for_request,
    side_hint, request_regions, validate_for_request, prompt_for_request, system_prompt,
    QUESTION_MESSAGES,axis_hint,messages_for_request)
from src.llm_edit.dialogue_payload import build_dialogue_payload
from src.llm_edit.colab_runtime import contract_for
from src.llm_edit.instruction_file import read_instruction
from src.llm_edit.apply_instruction import apply_instruction
from src.warping.common.editor import fingerprint
from tests.test_edit_demo import Detector, REGION, picture


def reply(action='nose.width.decrease', intensity='small', selection='all', question='none'):
    raw=json.dumps(dict(action=action,intensity=intensity,selection=selection,question=question,
        clarification=QUESTION_MESSAGES.get(question) if action.startswith('clarify.') else None))
    return decode_dialogue(raw),dict(raw=raw)


class ScriptedEngine:
    metadata=dict(model='controlled-dialogue-test',prompt_version=PROMPT_VERSION)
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
        self.assertEqual(current.dialogue_protocol,'face-dialogue-v3.1')

    def test_explicit_sides_constrain_the_grammar_not_the_decision_after_generation(self):
        for text,expected in [('Das rechte Auge leicht größer','image-right'),
                              ('Das bildrechte Auge größer','image-right'),
                              ('Das linke Auge kleiner','image-left'),
                              ('Die bildlinke Augenbraue höher','image-left'),
                              ('Das rechte Auge nach links verschieben','image-right')]:
            schema=schema_for_request(DialogueState().request(text))
            self.assertEqual(schema['anyOf'][0]['properties']['selection']['enum'],[expected])
            self.assertFalse(any('clarify.ambiguous_side' in branch['properties']['action']['enum'] for branch in schema['anyOf']))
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

    def test_singular_without_side_never_edits_both_or_guesses_one_side(self):
        for text,action in (('Das Auge deutlich größer','eyes.size.increase'),
                            ('Ein Ohr kleiner','ears.size.decrease'),
                            ('Die Augenbraue höher','eyebrows.shift_y.decrease')):
            for selection in ('all','image-left','image-right'):
                with self.assertRaises(ValueError):
                    validate_for_request(text,reply(action,selection=selection)[1]['raw'])
            valid=reply('clarify.ambiguous_side',question='side')
            self.assertEqual(validate_for_request(text,valid[1]['raw']),valid[0])

    def test_plural_and_explicit_side_keep_the_intended_selection(self):
        for text,selection in (('Die Augen größer','all'),('Beide Augen größer','all'),
                               ('Rechtes und linkes Auge größer','all'),('Das rechte Auge größer','image-right')):
            valid=reply('eyes.size.increase',selection=selection)
            self.assertEqual(validate_for_request(text,valid[1]['raw']),valid[0])
        with self.assertRaises(ValueError):
            validate_for_request('Die Augen größer',reply('eyes.size.increase',selection='image-left')[1]['raw'])

    def test_half_lip_opening_cannot_be_mislabelled_as_axis_question(self):
        text='Die rechte Unterlippenhälfte war etwas mehr offen'
        with self.assertRaises(ValueError):
            validate_for_request(text,reply('clarify.ambiguous',question='axis')[1]['raw'])
        valid=reply('clarify.unsupported',question='unsupported')
        self.assertEqual(validate_for_request(text,valid[1]['raw']),valid[0])

    def test_frozen_contract_and_dialogue_contract_are_separate(self):
        from src.llm_edit.prepare_colab import build_payload
        frozen,_=build_payload()
        payload=build_dialogue_payload()
        frozen_contract=contract_for(frozen)
        current=contract_for(payload)
        raw=reply()[1]['raw']
        self.assertEqual(current.decode_semantic(raw),decode_dialogue(raw))
        with self.assertRaises(ValueError):frozen_contract.decode_semantic(raw)
        self.assertEqual(current.schema_for_request('Das rechte Auge größer')['anyOf'][0]['properties']['selection']['enum'],['image-right'])
        self.assertEqual(current.request_regions('Die Oberlippen dicke ist deutlich dicker'),['upper_lip'])
        self.assertNotIn('nose (',current.prompt_for_request(payload['system_prompt'],'Oberlippe dicker'))
        self.assertEqual(frozen['prompt_version'],'semantic-v1')

    def test_inconsistent_question_cannot_trigger_an_edit(self):
        with self.assertRaises(ValueError):reply(question='axis')
        with self.assertRaises(ValueError):reply('clarify.ambiguous_side',question='none')

    def test_answer_and_repeated_edit_use_current_pixels_and_fresh_landmarks(self):
        engine=ScriptedEngine(reply('clarify.ambiguous',question='change'),reply(),reply())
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
            second=session.apply('Noch etwas mehr')
            self.assertEqual(len(engine.requests),2)
            self.assertEqual(second['interpretation']['source'],'dialogue_repeat')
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

    def test_lips_cannot_ask_side_or_switch_to_eyes(self):
        for text in ('Die Oberlippen dicke ist deutlich dicker','Die rechte Unterlippenhälfte war etwas mehr offen'):
            for invalid in (reply('clarify.ambiguous_side',question='side'), reply('eyes.size.increase')):
                with self.assertRaises(ValueError):validate_for_request(text,invalid[1]['raw'])
        valid=reply('upper_lip.upper_thickness.increase',intensity='strong')
        self.assertEqual(validate_for_request('Die Oberlippen dicke ist deutlich dicker',valid[1]['raw']),valid[0])
        unsupported=reply('clarify.unsupported',question='unsupported')
        self.assertEqual(validate_for_request('Die rechte Unterlippenhälfte war etwas mehr offen',unsupported[1]['raw']),unsupported[0])

    def test_unknown_target_schema_still_keeps_unpaired_selections_consistent(self):
        for branch in schema_for_request('Eine bisher unbekannte Umschreibung')['anyOf']:
            if 'nose.width.decrease' in branch['properties']['action']['enum']:
                self.assertEqual(branch['properties']['selection']['enum'],['all'])

    def test_answered_axis_is_forbidden_and_presented_as_real_conversation(self):
        state=DialogueState();decision,details=reply('clarify.ambiguous',question='axis')
        state.observe('Oberlippe mittel schmaler',decision,details['raw'])
        request=state.request('Vertikal')
        self.assertEqual(axis_hint(request),'vertical')
        with self.assertRaises(ValueError):validate_for_request(request,details['raw'])
        messages=messages_for_request(system_prompt(),request)
        self.assertEqual([message['role'] for message in messages],['system','user','assistant','user'])
        self.assertEqual(messages[1]['content'],'Oberlippe mittel schmaler')
        self.assertEqual(messages[-1]['content'],'Vertikal')
        self.assertNotIn('face_dialogue_v1',messages[-1]['content'])
        self.assertIn('vertical',messages[0]['content'])

    def test_explicit_lip_thickness_cannot_trigger_axis_question(self):
        for text in ('Die Unterlippe ist deutlich dicker','Oberlippe etwas dünner'):
            invalid=reply('clarify.ambiguous',question='axis')
            with self.assertRaises(ValueError):validate_for_request(text,invalid[1]['raw'])

    def test_noun_fragment_keeps_the_previous_eye_wish(self):
        state=DialogueState();decision,details=reply('clarify.ambiguous',question='change')
        state.observe('Das rechte Auge war höher',decision,details['raw'])
        context=json.loads(state.request('Die Höhe des rechten Auges'))
        self.assertEqual(context['pending'][0]['text'],'Das rechte Auge war höher')
        self.assertEqual(request_regions(json.dumps(context)),['eyes'])

    def test_model_question_is_shown_verbatim_and_legacy_exports_remain_readable(self):
        data=dict(action='clarify.ambiguous',intensity='small',selection='all',question='change',
            clarification='Sollen die Nasenflügel breiter werden oder höher liegen?')
        raw=json.dumps(data);state=DialogueState()
        self.assertEqual(state.observe('Nasenflügel größer',decode_dialogue(raw),raw),data['clarification'])
        legacy=json.dumps({key:value for key,value in data.items() if key!='clarification'})
        self.assertEqual(decode_dialogue(legacy),decode_dialogue(raw))
        with self.assertRaisesRegex(ValueError,'Veraltete'):validate_for_request('Nasenflügel größer',legacy)

    def test_pending_history_retains_original_wish_at_limit(self):
        state=DialogueState();decision,details=reply('clarify.ambiguous',question='change')
        for text in ('Oberlippe schmaler','Was meinst du?','Bitte anders fragen','Noch unklar','Weiter erklären'):
            state.observe(text,decision,details['raw'])
        self.assertEqual(state.pending[0]['text'],'Oberlippe schmaler')
        self.assertEqual(len(state.pending),4)

    def test_quality_check_never_counts_failed_inference_or_missing_context_as_success(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from src.llm_edit.dialogue_check import check_dialogue_engine
        engine=ScriptedEngine(*[ValueError('offline') for _ in range(13)])
        with redirect_stdout(StringIO()):report=check_dialogue_engine(engine)
        self.assertEqual(report['passed'],0)
        self.assertEqual(report['total'],13)
        self.assertTrue(report['complete'])
        self.assertTrue(all('error' in record for record in report['results']))

    def test_bundle_upgrade_retires_only_known_code_and_keeps_weights(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from src.llm_edit.colab_runtime import retire_previous_bundle
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);previous=root/'old';previous.mkdir()
            (previous/'bundle_manifest.json').write_text('{}')
            model=object();service=Mock();namespace=dict(engine=SimpleNamespace(model=model),llm_service=service)
            unrelated=object()
            modules={'src':object(),'src.llm_edit.dialogue':SimpleNamespace(__file__=str(previous/'src/llm_edit/dialogue.py')),
                     'transformers':unrelated}
            self.assertTrue(retire_previous_bundle(root/'new',namespace,modules))
            self.assertEqual(modules,{'transformers':unrelated})
            self.assertIs(namespace['engine'].model,model)
            self.assertIsNone(namespace['llm_service'])
            service.shutdown.assert_called_once();service.server_close.assert_called_once()
            modules={'src.llm_edit.dialogue':SimpleNamespace(__file__=str(root.parent/'unrelated.py'))}
            with self.assertRaisesRegex(RuntimeError,'anderen Ordner'):
                retire_previous_bundle(root/'new',namespace,modules)
            self.assertIn('src.llm_edit.dialogue',modules)

    def test_new_feature_discards_pending_even_when_model_fails(self):
        engine=ScriptedEngine(reply('clarify.ambiguous_side',question='side'),ValueError('offline'))
        with tempfile.TemporaryDirectory() as folder:
            session=EditSession(engine,folder,dialogue=True,iterative=True)
            session.set_image(picture()[1]);session.apply('Das Auge größer')
            with self.assertRaisesRegex(ValueError,'offline'):session.apply('Die Oberlippen dicke ist deutlich dicker')
            self.assertFalse(session.dialogue.pending)
            self.assertFalse(engine.requests[-1]['pending'])
            self.assertIsNone(engine.requests[-1]['last_edit'])

    def test_pending_axis_keeps_target_but_new_target_replaces_it(self):
        state=DialogueState();decision,details=reply('clarify.ambiguous',question='axis')
        state.observe('Oberlippe mittel schmaler',decision,details['raw'])
        self.assertEqual(request_regions(state.request('vertikal')),['upper_lip'])
        self.assertTrue(state.pending)
        request=state.request('Das rechte Auge größer')
        self.assertEqual(request_regions(request),['eyes']);self.assertFalse(state.pending)
        self.assertEqual(side_hint(request),'image-right')

    def test_repeat_is_bounded_and_reuses_only_successful_intent(self):
        state=DialogueState()
        self.assertEqual(state.repeat('noch etwas mehr')[0]['status'],'clarify')
        decision,details=reply('eyes.size.decrease',intensity='strong',selection='image-right')
        state.observe('Rechtes Auge deutlich kleiner',decision,details['raw'],applied=True)
        for text in ('noch etwas mehr','mehr davon','noch ein bisschen stärker'):
            repeated=state.repeat(text)[0]['instruction']
            self.assertEqual((repeated['region'],repeated['operation'],repeated['direction'],repeated['selection'],repeated['intensity']),
                             ('eyes','size','decrease','image-right','small'))
        self.assertEqual(state.repeat('bitte weniger stark')[0]['instruction']['direction'],'increase')
        for text in ('nicht noch mehr','Nase noch etwas mehr','doch lieber anders'):
            self.assertIsNone(state.repeat(text))
        question,raw=reply('clarify.ambiguous',question='axis');state.observe('Oberlippe schmaler',question,raw['raw'])
        self.assertIsNone(state.repeat('noch etwas mehr'))

    def test_invalid_old_model_response_never_reopens_side_question_for_lips(self):
        engine=ScriptedEngine(reply('clarify.ambiguous_side',question='side'))
        with tempfile.TemporaryDirectory() as folder:
            session=EditSession(engine,folder,dialogue=True,iterative=True);session.set_image(picture()[1])
            with self.assertRaises(ValueError):session.apply('Die Oberlippen dicke ist deutlich dicker')
            self.assertFalse(session.dialogue.pending)
            self.assertEqual(session.revision,0)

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
