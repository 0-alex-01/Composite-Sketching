import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.scripts.poster_csv import read_csv_table
from evaluation.scripts.poster_review import FIELDS,read_annotations


class AnnotationCSVTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.path=self.root/'annotations.csv'
        self.tasks=[dict(task_id=task_id,prompt_id='P01',attributes=[
            dict(id='frontal',label='Frontales Porträt'),
            dict(id='visual_man',label='Visuelle Passung zur Angabe Mann')])
            for task_id in ('439d45138c2d584bce05','f042eac05b8dc4d93ddf')]

    def test_exact_reported_tab_separated_data_including_omitted_final_empty_cell(self):
        text=('task_id\tprompt_id\tdisplay_order\tattribute_id\tattribute_label\trating\tusable\treason\n'
              '439d45138c2d584bce05\tP01\t1\tfrontal\tFrontales Porträt\t1\tnein\t\n'
              '439d45138c2d584bce05\tP01\t1\tvisual_man\tVisuelle Passung zur Angabe Mann\t0\t\t\n'
              'f042eac05b8dc4d93ddf\tP01\t2\tfrontal\tFrontales Porträt\t1\t\t\n'
              'f042eac05b8dc4d93ddf\tP01\t2\tvisual_man\tVisuelle Passung zur Angabe Mann\t0\tnein')
        self.path.write_bytes(text.encode('utf-8'));original=self.path.read_bytes()
        labels,info=read_annotations(self.root,self.tasks,path=self.path,return_format=True)
        self.assertEqual(info['delimiter'],'tab');self.assertEqual(info['rows'],4)
        for task in self.tasks:
            self.assertEqual(labels[task['task_id']]['attributes'],{'frontal':'teilweise erfüllt','visual_man':'nicht erfüllt'})
            self.assertIs(labels[task['task_id']]['usable'],False)
        self.assertEqual(self.path.read_bytes(),original)

    def test_common_delimiters_encodings_and_quoted_notes_keep_the_same_labels(self):
        rows=[dict(zip(FIELDS,[self.tasks[0]['task_id'],'P01','1','frontal','Frontales Porträt','2','ja','Brille; Farbe, Form\t"Zitat"\nzweite Zeile'])),
              dict(zip(FIELDS,[self.tasks[0]['task_id'],'P01','1','visual_man','Visuelle Passung zur Angabe Mann','NB','','']))]
        for delimiter in (',',';','\t'):
            for encoding in ('utf-8-sig','utf-16','cp1252'):
                with self.subTest(delimiter=delimiter,encoding=encoding):
                    stream=StringIO(newline='')
                    writer=csv.writer(stream,delimiter=delimiter)
                    writer.writerow([' '+field.upper()+' ' for field in FIELDS])
                    writer.writerows([[row[field] for field in FIELDS] for row in rows])
                    self.path.write_bytes(stream.getvalue().encode(encoding));original=self.path.read_bytes()
                    labels,info=read_annotations(self.root,self.tasks,path=self.path,return_format=True)
                    label=labels[self.tasks[0]['task_id']]
                    self.assertEqual(label['attributes'],{'frontal':'erfüllt','visual_man':'nicht beurteilbar'})
                    self.assertTrue(label['usable']);self.assertEqual(label['reasons'],[rows[0]['reason']])
                    self.assertIsNone(labels[self.tasks[1]['task_id']]['usable'])
                    self.assertEqual(info['delimiter'],'tab' if delimiter=='\t' else delimiter)
                    self.assertEqual(self.path.read_bytes(),original)

    def test_excel_separator_directive_blank_lines_and_empty_trailing_columns(self):
        for delimiter in (';','\t'):
            with self.subTest(delimiter=delimiter):
                text='sep='+delimiter+'\r\n'+delimiter.join(FIELDS+[''])+'\r\n\r\n'
                text+=delimiter.join([self.tasks[0]['task_id'],'P01','1','frontal','Frontales Porträt','0','','',''])+'\r\n'
                self.path.write_bytes(text.encode('utf-8-sig'))
                labels=read_annotations(self.root,self.tasks,path=self.path)
                label=labels[self.tasks[0]['task_id']]
                self.assertEqual(label['attributes']['frontal'],'nicht erfüllt');self.assertIsNone(label['usable'])

    def test_missing_duplicate_and_unquoted_extra_fields_report_actual_problem(self):
        self.path.write_text('task_id;rating\nabc;2\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'CSV-Spalten fehlen:.*attribute_id'):
            read_csv_table(self.path,required=FIELDS)
        self.path.write_text(','.join(FIELDS+['rating'])+'\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Doppelte CSV-Spaltennamen'):read_csv_table(self.path,required=FIELDS)
        self.path.write_text(','.join(FIELDS)+'\n'+','.join(['value']*9)+'\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Zu viele CSV-Werte in Zeile 2'):read_csv_table(self.path,required=FIELDS)
        self.path.write_bytes(b'PK\x03\x04workbook')
        with self.assertRaisesRegex(ValueError,'Excel-Arbeitsmappe'):read_csv_table(self.path,required=FIELDS)

    def test_uncertain_usable_remains_open_even_with_definite_answer_in_either_row_order(self):
        for value in ('unsicher','ja/unsicher','nein/unsicher','Ja (unsicher)','ja?','vielleicht','weiß nicht','ja/nein','eher ja','ja, aber unsicher'):
            for reverse in (False,True):
                with self.subTest(value=value,reverse=reverse):
                    rows=[]
                    for index,task in enumerate(self.tasks):
                        for attribute in task['attributes']:
                            rows.append(dict(zip(FIELDS,[task['task_id'],'P01',str(index+1),attribute['id'],attribute['label'],
                                '2','ja' if index==0 else 'nein',''])))
                    rows[1]['usable']=value
                    with self.path.open('w',encoding='utf-8-sig',newline='') as stream:
                        writer=csv.DictWriter(stream,fieldnames=FIELDS,delimiter='\t');writer.writeheader()
                        writer.writerows(list(reversed(rows)) if reverse else rows)
                    original=self.path.read_bytes();labels=read_annotations(self.root,self.tasks,path=self.path)
                    label=labels[self.tasks[0]['task_id']]
                    self.assertIsNone(label['usable']);self.assertEqual(len(label['attributes']),2)
                    self.assertEqual(label['uncertainties'][0]['original_value'],value)
                    self.assertEqual(label['uncertainties'][0]['field'],'usable')
                    self.assertFalse(labels[self.tasks[1]['task_id']]['usable'])
                    self.assertEqual(self.path.read_bytes(),original)

    def test_uncertain_rating_is_unresolved_while_nb_and_partial_keep_their_meaning(self):
        for value in ('unsicher','1/unsicher','erfüllt?','vielleicht'):
            with self.subTest(value=value):
                rows=[]
                for index,task in enumerate(self.tasks):
                    for attribute in task['attributes']:
                        rows.append(dict(zip(FIELDS,[task['task_id'],'P01',str(index+1),attribute['id'],attribute['label'],'2','ja',''])))
                for row,rating in zip(rows,[value,'NB','1','0']):row['rating']=rating
                with self.path.open('w',encoding='utf-8-sig',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
                labels=read_annotations(self.root,self.tasks,path=self.path)
                first=labels[self.tasks[0]['task_id']];second=labels[self.tasks[1]['task_id']]
                self.assertNotIn('frontal',first['attributes'])
                self.assertEqual(first['attributes']['visual_man'],'nicht beurteilbar')
                self.assertEqual(first['uncertainties'][0]['original_value'],value)
                self.assertTrue(first['usable'])
                self.assertEqual(second['attributes'],{'frontal':'teilweise erfüllt','visual_man':'nicht erfüllt'})

    def test_invalid_or_conflicting_decisions_still_fail_and_reason_text_is_only_a_note(self):
        task=self.tasks[0]
        rows=[dict(zip(FIELDS,[task['task_id'],'P01','1',a['id'],a['label'],'2','ja','unsicher bei der Haarfarbe'])) for a in task['attributes']]
        def write():
            with self.path.open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
        write();labels=read_annotations(self.root,self.tasks,path=self.path)
        self.assertTrue(labels[task['task_id']]['usable']);self.assertNotIn('uncertainties',labels[task['task_id']])
        rows[1]['usable']='nein';write()
        with self.assertRaisesRegex(ValueError,'Widersprüchliche Brauchbarkeitsbewertung'):read_annotations(self.root,self.tasks,path=self.path)
        rows[1]['usable']='jup';write()
        with self.assertRaisesRegex(ValueError,"gefunden 'jup' bei P01, Bild 1"):read_annotations(self.root,self.tasks,path=self.path)


if __name__=='__main__':unittest.main()
