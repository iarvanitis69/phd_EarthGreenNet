import unittest

import numpy as np

from earthgreen.delay_scan import DelaySpectrum, summarize, verify_cross


class DelayScanTests(unittest.TestCase):
    def test_exact_delay_sign_polarity_and_aliases(self):
        f=np.arange(1,5)*.5
        d1=np.exp(-2j*np.pi*f*.8);d2=np.exp(-2j*np.pi*f*.43)
        spectrum=DelaySpectrum(f,d1,d2,.5)
        result=spectrum.scan(-.8,.8,0.)
        self.assertAlmostEqual(result['delay'],.37,places=7)
        self.assertLess(result['loss'],1e-14)
        self.assertLess(result['certified_gap'],1.01e-8)
        self.assertLess(verify_cross(spectrum,result['delay'],1),1e-12)
        flipped=DelaySpectrum(f,-d1,d2,.5)
        best=flipped.scan(-5,5,0.,-1)
        self.assertAlmostEqual(best['delay'],.37,places=7)
        self.assertLess(best['loss'],1e-14)
        self.assertGreater(flipped.scan(-5,5,0.,1)['loss'],.1)
        wide=spectrum.scan(-100,100,0.)
        self.assertGreater(wide['alias_count'],result['alias_count'])
        self.assertAlmostEqual(wide['loss'],result['loss'],places=9)

    def test_narrow_intervals_and_random_phase_global_search(self):
        rng=np.random.default_rng(42)
        f=np.arange(1,13)*.5
        spectrum=DelaySpectrum(f,np.exp(1j*rng.uniform(-np.pi,np.pi,len(f))),np.ones(len(f),complex),.5)
        for bounds in ((-.1,.2),(-.2,.1),(-8.,8.)):
            grid=np.linspace(*bounds,100001)
            for polarity in (1,-1):
                result=spectrum.scan(*bounds,0.,polarity)
                dense_min=spectrum.curve(grid,polarity).min()
                self.assertLessEqual(result['loss'],dense_min+1e-8)
                self.assertLessEqual(result['certified_lower'],dense_min+1e-11)
                self.assertLess(result['certified_gap'],1.1e-8)
                self.assertGreaterEqual(result['delay'],bounds[0])
                self.assertLessEqual(result['delay'],bounds[1])
                self.assertLess(verify_cross(spectrum,result['delay'],polarity),1e-12)

    def test_frequency_lattice_validation_and_fundamental_period(self):
        f=np.array([1.,2.,3.])
        spectrum=DelaySpectrum(f,np.ones(3,complex),np.ones(3,complex),.5)
        self.assertEqual(spectrum.period,1.)
        with self.assertRaises(ValueError):
            DelaySpectrum(np.array([1.,2.123]),np.ones(2,complex),np.ones(2,complex),.5)

    def test_aggregate_uses_observation_weighting(self):
        rows=[]
        for n,value in ((1,0.),(3,2.)):
            rows.append(dict(band_high=2.,range='physical',split='training',frequencies=n,
                initial_cross=value,same_loss=value,opposite_loss=value,either_loss=value,
                same_lower=value,opposite_lower=value,either_lower=value))
        row=next(row for row in summarize(rows) if row['split']=='training')
        self.assertEqual(row['observations'],4)
        self.assertEqual(row['same'],1.5)


if __name__=='__main__':unittest.main()
