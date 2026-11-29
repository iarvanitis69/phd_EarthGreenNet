import tempfile
import unittest
from pathlib import Path
import h5py
import numpy as np
from earthgreen.data import Ray, read_pair_frequency_records, station_pairs


class StoredFrequencyTests(unittest.TestCase):
    def test_stored_mask_is_authoritative_and_missing_pairs_are_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            with h5py.File(Path(folder)/'input.hd5','w') as f:
                event=f.create_group('event')
                g=event.create_group('station_pairs/A__B_FNN_phase.npz')
                g.attrs.update(station_1='A',station_2='B',time_reference_ns=1)
                g['common_freqs']=[1.,2.,3.]
                g['valid_frequency_mask']=[True,False,True]
                g['freqs']=[1.,3.]
                records=read_pair_frequency_records(event)
                def ray(station):
                    return Ray('e',station,np.array([0]),np.array([1.]),np.array([1.,2.,3.]),
                               np.ones(3,complex),np.ones(3,bool),1,'L',records)
                a,b,c=ray('A'),ray('B'),ray('C')
                pairs=list(station_pairs([a,b,c]))
                self.assertEqual(len(pairs),1)
                np.testing.assert_array_equal(a.frequencies[pairs[0][2]],[1.,3.])
                # A station's phase mask can only remove approved frequencies.
                b.mask[2]=False
                np.testing.assert_array_equal(list(station_pairs([a,b]))[0][2],[0])
                # Never substitute a nearby bin for a stored approved frequency.
                b.frequencies[2]=3.001
                with self.assertRaisesRegex(ValueError,'missing'):
                    list(station_pairs([a,b]))
                g['freqs'][1]=2.
                with self.assertRaisesRegex(ValueError,'freqs !='):
                    read_pair_frequency_records(event)
