import unittest

import numpy as np

from earthgreen.frequency_check import BANDS, band_mask, exact_frequency_rows, fixed_delay_losses, frequency_profiles, residuals


class FrequencyCheckTests(unittest.TestCase):
    def test_disjoint_bands_cover_boundary_frequencies_once(self):
        f=np.array([.5,1.,2.,2.+5e-13,5.,10.,20.,30.])
        coverage=sum(band_mask(f,low,high,first=low==.5).astype(int) for low,high in BANDS)
        np.testing.assert_array_equal(coverage,np.ones(len(f)))

    def test_polarity_is_not_chosen_per_frequency(self):
        f=np.array([.5,1.]);d1=np.array([1.+0j,-1.+0j]);d2=np.ones(2,complex)
        values,sign=fixed_delay_losses(f,d1,d2,0.,0.,0.)
        self.assertEqual(sign,1)
        np.testing.assert_array_equal(values['broadband_either'],[0.,4.])
        self.assertEqual(values['broadband_either'].mean(),2.)
        for frequency,angle in zip(f,[.8,-1.4]):
            delay=-angle/(2*np.pi*frequency)
            self.assertLess(float(residuals(np.array([frequency]),np.array([np.exp(1j*angle)]),np.ones(1),delay)[0]),1e-25)

    def test_frequency_bins_preserve_observation_weighted_mean(self):
        arrays=dict(frequency_hz=np.array([.5,1.,1.5,2.,2.5,30.]),split=np.array([0,0,0,1,1,1]))
        for key in ('reference','reference_flipped','broadband_same','broadband_opposite','broadband_either'):
            arrays[key]=np.arange(6,dtype=float)
        rows=frequency_profiles(arrays)
        combined=[r for r in rows if r['split']=='combined']
        count=sum(r['observations'] for r in combined)
        mean=sum(r['observations']*r['reference'] for r in combined)/count
        self.assertEqual(count,6)
        self.assertEqual(mean,arrays['reference'].mean())
        exact=[r for r in exact_frequency_rows(arrays) if r['split']=='combined']
        self.assertEqual(sum(r['observations'] for r in exact),6)
        self.assertEqual(sum(r['observations']*r['reference'] for r in exact)/6,arrays['reference'].mean())


if __name__=='__main__':unittest.main()
