"""Selection-only tests: no Eikonal, Optuna, data loading or inversion execution."""
from copy import deepcopy
import unittest
from new_idea_eikonal.settings import load_config
from new_idea_eikonal.training.epoch_loop import pilot_event_ids

class SingleEventSelectionTests(unittest.TestCase):
    def setUp(self):
        self.config=deepcopy(load_config())
        self.config['training'].update(pilot_event_id='middle',pilot_events=1,pilot_validation_events=0)
        self.splits=dict(training=['first','middle'],pilot_training=['first'],validation=['validation'],test=['test'])

    def test_explicit_training_event_overrides_pilot_order_without_changing_memberships(self):
        original=deepcopy(self.splits)
        training,validation=pilot_event_ids(self.splits,self.config)
        self.assertEqual(training,['middle']);self.assertEqual(validation,[])
        self.assertEqual(self.splits,original)

    def test_heldout_and_missing_events_are_rejected(self):
        for eid in ('validation','test','missing'):
            with self.subTest(eid=eid):
                self.config['training']['pilot_event_id']=eid
                with self.assertRaisesRegex(ValueError,'not an available training event'):
                    pilot_event_ids(self.splits,self.config)

    def test_default_pilot_order_and_validation_are_preserved(self):
        self.config['training'].pop('pilot_event_id')
        self.config['training']['pilot_validation_events']=1
        self.assertEqual(pilot_event_ids(self.splits,self.config),(['first'],['validation']))

    def test_empty_validation_without_explicit_event_is_rejected(self):
        self.config['training'].pop('pilot_event_id')
        with self.assertRaisesRegex(ValueError,'explicit single'):
            pilot_event_ids(self.splits,self.config)

if __name__=='__main__':unittest.main()
