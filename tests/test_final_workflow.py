from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from PIL import Image
from src.integrated_prototype.language import GermanInterpreter,control
from src.integrated_prototype.geometry import compose
from src.integrated_prototype.session import IntegratedSession,ExistingTools
from tests.test_integrated_prototype import decision


class GermanTests(unittest.TestCase):
    def test_local_qwen_checks_allocation_once_and_reuses_loaded_model(self):
        import json
        from unittest.mock import patch
        from src.integrated_prototype.language import LocalQwenActions
        with patch('src.llm_edit.local_model.load_model') as load,patch('src.integrated_prototype.resources.require_ram') as preflight:
            load.return_value.create_chat_completion.return_value=dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(decision())))])
            engine=LocalQwenActions();engine.interpret('Nase schmaler');engine.interpret('Nase breiter')
            self.assertEqual(load.call_count,1);self.assertEqual(preflight.call_count,1)

    def test_compound_request_validates_every_clause_before_any_edit(self):
        from src.integrated_prototype.browser import BrowserWorkbench
        with TemporaryDirectory() as tmp:
            class Tools(ExistingTools):
                def warp(inner,image,plan,folder,recipes=()):
                    pixels=np.asarray(image).copy();pixels[0,0]=(pixels[0,0]+1)%255
                    return Image.fromarray(pixels),dict(message='test adapter')
            session=IntegratedSession(tmp,tools=Tools());stream=BytesIO();Image.new('RGB',(40,40)).save(stream,format='PNG');session.load(stream.getvalue())
            workbench=BrowserWorkbench(session=session)
            try:
                workbench.run('text',dict(text='Die Nase breiter und die Lippen voller'))
                self.assertIsNone(workbench.error);self.assertEqual(session.cursor,2);self.assertEqual(session.queued,[])
                workbench.run('text',dict(text='Die Nase breiter und eine unbekannte Änderung'))
                self.assertEqual(session.cursor,2);self.assertIsNone(session.pending)
                # Remote/local-Qwen follow-ups must see the confirmed state
                # selected by Undo, not a discarded future edit.
                from unittest.mock import Mock
                session.control('undo');engine=Mock();engine.interpret.return_value=(decision(),{})
                session.engine=engine;session.interpret('Noch etwas weniger')
                request=engine.interpret.call_args.args[0]
                self.assertIn('"region": "nose"',request);self.assertIn('Neuer Wunsch: Noch etwas weniger',request)
            finally:workbench.close()

    def test_supported_controls_and_negation(self):
        cases=[('Die gesamte Nase ein kleines bisschen kürzer','nose','height','decrease'),
               ('Die Nase war breiter','nose','width','increase'),
               ('Die Oberlippe war voller','upper_lip','upper_thickness','increase'),
               ('Die Lippen voller','lips','thickness','increase'),
               ('Die Augen weiter auseinander','eyes','spacing','increase'),
               ('Der Kiefer markanter','face','jaw_angularity','increase'),
               ('Die Wangen schmaler','face','cheek_width','decrease')]
        interpreter=GermanInterpreter()
        for text,region,operation,direction in cases:
            with self.subTest(text=text):
                result,details=interpreter.interpret(text)
                self.assertEqual(result['status'],'edit')
                self.assertEqual((result['action']['region'],result['action']['operation'],result['action']['direction']),(region,operation,direction))
                self.assertEqual(details['kind'],'deterministic_rules')
        for text in ['Die Nase nicht größer','Keine Augen verändern','Nichts ändern']:
            self.assertNotEqual(interpreter.interpret(text)[0]['status'],'edit')
        self.assertEqual(interpreter.interpret('Die Nase breiter und die Augen größer')[0]['status'],'clarify')
        self.assertEqual(control('Mach das wieder rückgängig'),'undo')
        last=cases[1];action=interpreter.interpret(last[0])[0]['action']
        self.assertEqual(interpreter.interpret('Nein, doch ein bisschen weniger',action)[0]['action']['direction'],'decrease')

    def test_positions_beard_color_and_forehead_height(self):
        interpreter=GermanInterpreter()
        for text,region in [('Die Nase höher','nose'),('Die Augenbrauen tiefer','eyebrows'),('Die Ohren höher','ears')]:
            value,_=interpreter.interpret(text);self.assertEqual(value['action']['region'],region);self.assertEqual(value['action']['operation'],'shift_y')
        self.assertEqual(interpreter.interpret('Die Stirn höher')[0]['action']['operation'],'forehead_height')
        value,_=interpreter.interpret('Einen dunkelbraunen Vollbart hinzufügen')
        self.assertEqual(value['action']['tool'],'inpaint');self.assertEqual(value['action']['color'],'dark_brown')
        value,_=interpreter.interpret('Den Bart entfernen und Schnurrbart behalten')
        self.assertEqual(value['action']['style'],'beard_only')
        for text in ['Nur den linken Bart dunkler','Nur die linke Oberlippe voller','Die Nasenspitze breiter']:
            self.assertNotEqual(interpreter.interpret(text)[0]['status'],'edit')


class GeometryTests(unittest.TestCase):
    def test_composition_samples_previous_field_at_new_coordinates(self):
        image=Image.new('RGB',(40,40));y,x=np.mgrid[:40,:40]
        previous=np.stack((x+.05*x,y),axis=-1).astype('float32')
        sx=x[5:30,5:30]+.4;sy=y[5:30,5:30].astype(float)
        _,field=compose(image,previous,(5,5,30,30),sx,sy,image)
        np.testing.assert_allclose(field[5:30,5:30,0],sx*1.05,atol=4e-6)
        self.assertGreater(float(abs(field[10,10,0]-(previous[10,10,0]+.4))),.01)


class VariantTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.calls=[];self.fail=False
        class Tools(ExistingTools):
            def inpaint(inner,image,mask,plan,folder,progress):
                self.calls.append((np.asarray(image).copy(),deepcopy(plan)))
                if self.fail:raise ValueError('controlled failure')
                pixels=np.asarray(image).copy();pixels[np.asarray(mask)>0]=plan['job']['parameters']['seed']%200+20
                return Image.fromarray(pixels),dict(model='test-double')
        self.session=IntegratedSession(self.tmp.name,tools=Tools())
        image=Image.new('RGB',(40,40),(3,4,5));stream=BytesIO();image.save(stream,format='PNG');self.session.load(stream.getvalue())
        self.base=np.asarray(self.session.current).copy();self.mask=Image.new('L',(40,40));self.mask.paste(255,(10,10,20,20))
    def prepare(self):self.session.prepare(decision('inpaint'),mask=self.mask)
    def test_three_and_five_only_selection_commits_once_undo_redo_and_export(self):
        for count in (3,5):
            self.prepare();self.calls=[]
            self.session.generate_variants(count=count,reviewed=True)
            self.assertEqual(len(self.calls),count);self.assertEqual(self.session.cursor,0)
            for image,plan in self.calls:np.testing.assert_array_equal(image,self.base)
            batch=self.session.variants;self.assertEqual(len(set(batch['seeds'])),count)
            self.session.select_variant(batch['candidates'][0]['id'],batch['id'])
            self.assertEqual(self.session.cursor,1);selected=np.asarray(self.session.current).copy()
            self.session.control('undo');np.testing.assert_array_equal(self.session.current,self.base)
            self.session.control('redo');np.testing.assert_array_equal(self.session.current,selected)
            self.assertGreater(len(self.session.export_bundle()),100)
            with self.assertRaises(ValueError):self.session.select_variant(batch['candidates'][0]['id'],batch['id'])
            self.session.control('reset')
    def test_failure_cancel_and_invalid_count_keep_confirmed_image(self):
        self.prepare();self.fail=True
        with self.assertRaises(ValueError):self.session.generate_variants(reviewed=True)
        self.assertEqual(self.session.cursor,0);np.testing.assert_array_equal(self.session.current,self.base)
        with self.assertRaises(ValueError):self.session.generate_variants(count=4,reviewed=True)
        self.fail=False;self.session.generate_variants(reviewed=True,cancelled=lambda:True)
        self.assertIsNone(self.session.variants);self.assertEqual(self.session.cursor,0)
