"""Geometry-only regression checks; never run Eikonal, Optuna or inversion."""
from copy import deepcopy
import itertools
import json
from pathlib import Path
import tempfile
import unittest
import h5py
import numpy as np
import yaml
from new_idea_eikonal.model.grid import load_model,read_geometry


class GridReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.folder=Path(self.tmp.name)
        self.config=dict(reference_velocity_model='reference',velocity_bounds=[.8,1.2])
        config=dict(STUDY_AREA=dict(corners=dict(bottom_SW=dict(local=[0,0,0],geo=[0,0,2]),
                    top_SW=dict(local=[0,0,2],geo=[0,0,0]),top_NE=dict(local=[2,2,2],geo=[1,1,0]))),
                    reference=dict(depth_bin_edges_km=[0,1,2],Vp=[4,5]))
        (self.folder/'config.yaml').write_text(yaml.safe_dump(config))

    def tearDown(self):self.tmp.cleanup()

    def archive(self,copies=1,missing=None,conflict=False,shift=False,metadata_count=8):
        with h5py.File(self.folder/'voxel_info.hd5','w') as f:
            records=f.create_group('collections/voxel_info/records')
            for generation in range(copies):
                for index in itertools.product(range(2),repeat=3):
                    if index==missing:continue
                    xyz=np.array(index,dtype=float)+.5
                    if shift:xyz+=.1
                    if conflict and generation==1 and index==(0,0,0):xyz[0]+=.01
                    value=dict(data=dict(value=dict(voxel=','.join(map(str,index)),coords=xyz.tolist())))
                    records.create_dataset(f'g{generation}_{index}.json',data=json.dumps(value))
            metrics=f.create_group('collections/voxel_info/metrics')
            for n in range(2):
                metrics.create_dataset(f'metrics_{n}.json',data=json.dumps(dict(header=dict(
                    number_of_voxels=metadata_count,grid_shape=dict(n=2,m=2,l=2)))))

    def test_identical_generations_produce_exactly_the_same_grid_and_bounds(self):
        self.archive();one=load_model(self.folder,self.config)
        self.archive(copies=2);two=load_model(self.folder,self.config)
        _,_,audit=read_geometry(self.folder/'voxel_info.hd5')
        self.assertEqual(audit,dict(stored_records=16,unique_voxels=8,identical_duplicate_records=8))
        for name in ('centers','origin','spacing','depth','reference','minimum','maximum'):
            np.testing.assert_array_equal(getattr(one,name),getattr(two,name))
        np.testing.assert_allclose(two.depth[...,0],1.5)
        np.testing.assert_allclose(two.depth[...,1],.5)
        np.testing.assert_allclose(two.minimum,two.reference/1.2)
        np.testing.assert_allclose(two.maximum,two.reference/.8)

    def test_conflicting_duplicates_are_rejected(self):
        self.archive(copies=2,conflict=True)
        with self.assertRaisesRegex(ValueError,'Conflicting voxel coordinates'):
            load_model(self.folder,self.config)

    def test_real_hole_is_not_hidden_by_duplicate_records(self):
        self.archive(copies=2,missing=(1,1,1))
        with self.assertRaisesRegex(ValueError,'Unique voxel indices do not form a complete'):
            load_model(self.folder,self.config)

    def test_inconsistent_metadata_is_rejected(self):
        self.archive(copies=2,metadata_count=16)
        with self.assertRaisesRegex(ValueError,'metadata count conflicts with unique'):
            load_model(self.folder,self.config)

    def test_invalid_regular_grid_centers_are_rejected(self):
        self.archive(copies=2,shift=True)
        with self.assertRaisesRegex(ValueError,'regular Cartesian grid'):
            load_model(self.folder,self.config)

if __name__=='__main__':unittest.main()
