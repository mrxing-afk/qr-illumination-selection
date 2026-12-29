import unittest
import numpy as np
from qrshadow.files import ROOT, load_json, read_image
from qrshadow.methods import Parameters, compensate, decode, sauvola
from qrshadow.structure import pattern_score, select_candidate


class CoreChecks(unittest.TestCase):
    def test_split_integrity(self):
        rows=load_json(ROOT/'data/manifest.json')
        dev={r['payload'] for r in rows if r['split']=='dev'}
        test={r['payload'] for r in rows if r['split']=='test'}
        self.assertFalse(dev & test)
        self.assertEqual(len(dev),20)
        self.assertEqual(len(test),60)
        self.assertFalse(any(r['family']=='wave' for r in rows if r['split']=='dev'))

    def test_clean_generation(self):
        rows=load_json(ROOT/'data/manifest.json')
        for r in rows:
            if r['family']=='clean':
                self.assertEqual(decode(read_image(ROOT/r['image'])),r['payload'])

    def test_constant_images(self):
        for value in [0,18,128,238,255]:
            image=np.full((120,120),value,dtype=np.uint8)
            for output in [compensate(image,Parameters()),sauvola(image)]:
                self.assertEqual(output.shape,image.shape)
                self.assertEqual(output.dtype,np.uint8)
                self.assertTrue(np.isfinite(output).all())
            self.assertEqual(pattern_score(image),0)

    def test_label_free_determinism(self):
        r=next(r for r in load_json(ROOT/'data/manifest.json') if r['family']=='linear')
        image=read_image(ROOT/r['image']);p=Parameters()
        a,label_a=select_candidate(image,p);b,label_b=select_candidate(image,p)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(label_a,label_b)


if __name__=='__main__':
    unittest.main()
