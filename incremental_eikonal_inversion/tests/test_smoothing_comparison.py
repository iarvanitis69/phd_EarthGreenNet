"""Frozen candidates and matched budgets are part of the experimental design."""
from copy import deepcopy
import json
import unittest
import numpy as np
from incremental_eikonal_inversion.compare_smoothing import (
    REFERENCE, LAMBDAS, archived_candidates, smoothing_config, truth_problem, state_id, common_accepted)
from incremental_eikonal_inversion.convergence import numeric_state, same_state
from incremental_eikonal_inversion.settings import load_config
from incremental_eikonal_inversion.state import ModelState
from .test_smoothing import observation


class ComparisonTests(unittest.TestCase):
    def test_all_126_historical_parameters_preserved_without_transform(self):
        reference=json.loads(REFERENCE.read_text());before=deepcopy(reference)
        copy=archived_candidates(reference)
        self.assertEqual(copy['episodes'],reference['episodes'])
        self.assertEqual(copy['trial_count'],126)
        self.assertEqual(copy['trials_with_a_outside_unit_interval'],58)
        self.assertGreater(copy['max_ray_a'],1.)
        self.assertLess(copy['min_ray_a'],-1.)
        copy['episodes'][0]['trials'][0]['params']['a_0']=9.
        self.assertEqual(reference,before)

    def test_paired_configurations_differ_only_in_lambda_and_id(self):
        config=load_config();original=deepcopy(config);baseline=None
        self.assertEqual(config['search']['ray_a_bounds'],[-10.,10.])
        for strength in LAMBDAS:
            value=smoothing_config(config,strength)
            self.assertEqual(value['search']['ray_a_bounds'],[-2.,2.])
            self.assertEqual(value['processing']['max_geometry_passes'],12)
            value.pop('config_id');value['spatial_smoothing'].pop('lambda')
            if baseline is None:baseline=value
            self.assertEqual(value,baseline)
        self.assertEqual(config,original)

    def test_geology_observations_and_zero_model_are_shared_between_lambdas(self):
        config=load_config()
        for profile in ('smooth','sharp'):
            g,truth,events,h=truth_problem(config,profile)
            identities=set()
            for strength in LAMBDAS:
                state=ModelState(g,smoothing_config(config,strength))
                identities.add(state_id(state))
                self.assertFalse(state.rays)
                np.testing.assert_array_equal(state.a,0.)
            self.assertEqual(len(identities),1)
            g2,t2,e2,_=truth_problem(config,profile)
            np.testing.assert_array_equal(truth,t2)
            for e,f in zip(events,e2):np.testing.assert_array_equal(e.observed,f.observed)

    def test_cycle_requires_same_raw_and_smoothed_state_and_times(self):
        config=load_config();g,_,events,_=truth_problem(config,'smooth')
        state=ModelState(g,smoothing_config(config,.5));tx=state.transaction()
        ray=observation('one',1.8,[0]);tx.replace_ray(ray)
        first=numeric_state(tx,[ray],[1.])
        for key in ('a_data','a_values','times'):
            different=deepcopy(first);different[key]=different[key]+.001
            self.assertFalse(same_state(first,different,config['voxel_averaging']))
        self.assertTrue(same_state(first,deepcopy(first),config['voxel_averaging']))

    def test_loss_comparison_uses_intersection_of_accepted_candidates(self):
        rows=[]
        for strength,accepted in ((0.,{0,1}),(.5,{0,2})):
            for trial in range(3):
                rows.append(dict(strength=strength,context='same',trial=trial,accepted=trial in accepted,
                                 mse_s2=trial+strength,slowness_relative_error=.1))
        result=common_accepted(rows)
        self.assertEqual(result['keys'],[['same',0]])
        self.assertEqual([r['mse_s2']['mean'] for r in result['summary']],[0.,.5])


if __name__=='__main__':unittest.main()
