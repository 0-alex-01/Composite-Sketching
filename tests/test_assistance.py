"""Help contract and state preservation; model intent classification is controlled."""
import copy
import json
import tempfile
import unittest
from unittest.mock import patch

from src.browser_app.server import create_server
from src.browser_app.workbench import Workbench
from src.edit_demo.session import EditSession
from src.llm_edit.assistance import capabilities_text, help_decision
from src.llm_edit.dialogue import validate_for_request
from src.llm_edit.instruction_file import decode_raw
from src.warping.common.editor import fingerprint
from tests.test_browser_app import request, running_server, wait_job
from tests.test_dialogue import ScriptedEngine, reply
from tests.test_edit_demo import Detector, REGION, picture


class AssistanceTests(unittest.TestCase):
    def test_help_contract_works_in_scoped_and_pending_requests(self):
        decision,details=help_decision()
        for text in ('Was kann ich ändern?', 'Welche Möglichkeiten habe ich bei der Nase?',
                     'Was kann ich an einem Auge ändern?'):
            self.assertEqual(validate_for_request(text,details['raw']),decision)
        for key,value in (('intensity','strong'),('selection','image-right'),
                          ('question','side'),('clarification','Nase schmaler?')):
            raw=dict(json.loads(details['raw']),**{key:value})
            with self.assertRaises(ValueError):validate_for_request('Was kann ich ändern?',json.dumps(raw))
        with self.assertRaisesRegex(ValueError,'keine Warping-Anweisung'):decode_raw(details['raw'])

    def test_catalog_answer_is_targeted_and_honest_about_availability(self):
        text=capabilities_text('Was kann ich an der Nase ändern?')
        self.assertIn('Nasenrücken',text)
        self.assertNotIn('Augen:',text)
        self.assertNotIn('Oberlippe:',text)
        text=capabilities_text('Was kann ich an den Haaren ändern?',available=('nose',),detected=True)
        self.assertIn('nicht per Text verfügbar: Haare',text)
        self.assertIn('Nase:',text)
        self.assertNotIn('Haare:',text)
        self.assertNotIn('Augen:',text)
        self.assertIn('kein bearbeitbarer Bereich',capabilities_text(available=(),detected=True))

    def test_shortcut_needs_neither_image_model_nor_landmarks(self):
        engine=ScriptedEngine()
        with tempfile.TemporaryDirectory() as folder:
            session=EditSession(engine,folder,dialogue=True,iterative=True)
            with (patch.object(session,'_detect',side_effect=AssertionError('No detection')),
                  patch('src.edit_demo.session.execute',side_effect=AssertionError('No warp'))):
                outcome=session.apply('/help')
            self.assertEqual(outcome['status'],'help')
            self.assertEqual(outcome['interpretation']['source'],'capability_help')
            self.assertEqual(session.revision,0)
            self.assertFalse(engine.requests)
            self.assertIsNone(session.original)
            self.assertIsNone(session.last_edit)
            self.assertIn('Phantombild',session.dialogue.messages[-1]['text'])

    def test_help_retains_pixels_download_and_repeat_intent(self):
        engine=ScriptedEngine(reply(),help_decision())
        with tempfile.TemporaryDirectory() as folder,patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})):
            session=EditSession(engine,folder,detector_factory=Detector,dialogue=True,iterative=True)
            session.set_image(picture()[1]);first=session.apply('Nase schmaler')
            before=(fingerprint(session.current),session.revision,session.current_path,
                    copy.deepcopy(session.dialogue.last_edit),len(session.versions))
            with patch('src.edit_demo.session.execute',side_effect=AssertionError('No warp')):
                outcome=session.apply('Was kann ich an der Nase ändern?')
            self.assertEqual(outcome['status'],'help')
            self.assertEqual((fingerprint(session.current),session.revision,session.current_path,
                session.dialogue.last_edit,len(session.versions)),before)
            self.assertIs(session.last_edit,first)
            self.assertTrue(session.result_archive().is_file())
            repeated=session.apply('noch etwas mehr')
            self.assertEqual(repeated['status'],'edited')
            self.assertEqual(repeated['decision'],first['decision'])
            self.assertEqual(len(engine.requests),2)

    def test_help_about_new_feature_does_not_discard_pending_question(self):
        engine=ScriptedEngine(reply('clarify.ambiguous_side',question='side'),help_decision())
        with tempfile.TemporaryDirectory() as folder:
            session=EditSession(engine,folder,dialogue=True,iterative=True)
            session.set_image(picture()[1]);session.apply('Das Auge deutlich größer')
            pending=copy.deepcopy(session.dialogue.pending)
            session.apply('Welche Möglichkeiten habe ich bei der Nase?')
            self.assertEqual(session.dialogue.pending,pending)
            request_context=session.dialogue.request('Bildrechts')
            self.assertEqual(json.loads(request_context)['pending'],pending)
            expected=reply('eyes.size.increase',intensity='strong',selection='image-right')
            self.assertEqual(validate_for_request(request_context,expected[1]['raw']),expected[0])

    def test_http_help_and_session_shortcut_work_without_connection(self):
        with tempfile.TemporaryDirectory() as folder:
            workbench=Workbench(folder)
            try:
                with running_server(create_server(workbench,0)) as url:
                    with request(url+'/api/help') as response:answer=json.load(response)
                self.assertEqual(answer['status'],'help')
                self.assertIn('Phantombild',answer['message'])
                self.assertFalse(workbench.sessions)
                ident=workbench.upload(picture()[1],'face.png')['image_id']
                outcome=wait_job(workbench,workbench.submit(ident,'text',{'text':'/help'})['id'])
                self.assertEqual(outcome['status'],'done',outcome)
                self.assertEqual(outcome['outcome']['status'],'help')
                self.assertNotIn('result_id',outcome['outcome'])
                self.assertFalse(workbench.results)
            finally:workbench.close()


if __name__=='__main__':unittest.main()
