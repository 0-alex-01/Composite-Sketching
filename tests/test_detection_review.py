"""Uncertain recognition is retained, but cannot authorize a destructive edit."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
from PIL import Image
from src.appearance.masks import MaskProvider
from src.appearance.beard import BeardSegmenter
from src.appearance.service import AppearanceService,mask_payload
from tests.test_appearance import sample,png,wait
from tests.test_beard_segmentation import prediction,landmarks


class ReviewTests(unittest.TestCase):
    def service(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        image,mask=sample();provider=Mock()
        provider.generate.return_value=(mask,dict(provider='candidate',review_required=True,confidence_status='uncertain'))
        remote=Mock();service=AppearanceService(temporary.name,provider=provider,remote=remote)
        self.addCleanup(service.close);ident=service.upload(png(image))['image_id']
        payload=dict(image_id=ident,revision=0,region='beard')
        self.assertEqual(wait(service,service.submit(dict(payload,action='mask')))['status'],'done')
        return service,payload,mask,remote

    def test_candidate_04048_and_real_bear_conditions_are_retained(self):
        support=np.zeros((100,100));support[40:90,30:70]=1
        model=Mock();segmenter=BeardSegmenter();segmenter.model=model
        for score,status in [(.4048,'uncertain'),(.65,'uncertain'),(.833,'plausible'),(.8792,'plausible')]:
            model.predict.return_value=[prediction([support],[0],[score])]
            mask,meta=segmenter.segment(Image.new('RGB',(100,100)),landmarks())
            self.assertTrue(mask.getbbox());self.assertEqual(meta['confidence_status'],status)
            self.assertTrue(meta['review_required']);self.assertEqual(model.predict.call_args.kwargs['conf'],.25)

    def test_unreviewed_candidate_never_calls_gpu_or_exports_a_request(self):
        service,payload,mask,remote=self.service()
        for action in ('export_inpaint','inpaint'):
            result=wait(service,service.submit(dict(payload,action=action,operation='remove_beard',
                prompt='A clean-shaven face',mask=mask_payload(mask))))
            self.assertEqual(result['status'],'error');self.assertIn('prüfen',result['error'])
        remote.run.assert_not_called();self.assertIsNone(service.entry(payload['image_id'])['latest'])
        self.assertFalse((service.entry(payload['image_id'])['folder']/'requests').exists())

    def test_head_hair_is_not_a_beard_even_with_a_high_class_score(self):
        support=np.zeros((100,100));support[5:35,20:80]=1
        model=Mock();model.predict.return_value=[prediction([support],[0],[.95])]
        segmenter=BeardSegmenter();segmenter.model=model
        with self.assertRaisesRegex(ValueError,'Kein Bart'):
            segmenter.segment(Image.new('RGB',(100,100)),landmarks())

    def test_review_is_bound_to_pixels_revision_and_cannot_be_a_boolean(self):
        service,payload,mask,remote=self.service()
        review=service.review_mask(dict(payload,mask=mask_payload(mask),confirmed=True))
        valid=dict(payload,action='export_inpaint',operation='remove_beard',prompt='A clean-shaven face',
            mask=mask_payload(mask),review_token=review['review_token'])
        self.assertEqual(wait(service,service.submit(valid))['status'],'done')
        changed=mask.copy();changed.putpixel((0,0),255)
        for modifications in [dict(mask=mask_payload(changed)),dict(review_token=True),dict(review_token='wrong')]:
            self.assertEqual(wait(service,service.submit(dict(valid,**modifications)))['status'],'error')
        wait(service,service.submit(dict(payload,action='mask')))
        self.assertEqual(wait(service,service.submit(valid))['status'],'error')
        with self.assertRaises(ValueError):service.review_mask(dict(payload,mask=mask_payload(mask),confirmed=1))

    @patch('src.appearance.masks.detect_landmarks',return_value=dict(pixel_xy=landmarks()))
    def test_hair_probability_is_a_review_signal_not_a_cutoff(self,_landmarks):
        provider=MaskProvider()
        provider.segmenter=SimpleNamespace(parser=SimpleNamespace(label_names=['background','hair']))
        for region,score,status in [((5,5,80,40),.95,'plausible'),((5,5,8,8),.8,'uncertain'),((0,0,100,100),.99,'uncertain')]:
            labels=np.zeros((100,100),dtype='int64');left,top,right,bottom=region;labels[top:bottom,left:right]=1
            provider.segmenter.segment_with_confidence=lambda *a,**kw:(labels,np.full((100,100),score))
            mask,meta=provider.generate(Image.new('RGB',(100,100)),'hair')
            self.assertTrue(mask.getbbox());self.assertEqual(meta['confidence_status'],status);self.assertTrue(meta['review_required'])

    def test_hair_segmentation_never_bypasses_multiple_face_landmark_rejection(self):
        provider=MaskProvider();provider.segmenter=Mock()
        with patch('src.appearance.masks.detect_landmarks',side_effect=ValueError('2 Gesichter')):
            with self.assertRaisesRegex(ValueError,'2 Gesichter'):provider.generate(Image.new('RGB',(100,100)),'hair')
        provider.segmenter.segment.assert_not_called()
        provider.segmenter.segment_with_confidence.assert_not_called()


if __name__=='__main__':unittest.main()
