"""A crash after a commit must replay dependency discovery without double votes."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.engine import candidate
from incremental_eikonal_inversion.state import ModelState
from incremental_eikonal_inversion.storage import load
from incremental_eikonal_inversion.workflow import run
from .helpers import problem


class WorkflowTests(unittest.TestCase):
    def test_interruption_after_commit_resumes_at_next_event_with_same_ray_counts(self):
        c,g,e=problem();f=Eikonal(g,c['solver']);s=ModelState(g)
        e=replace(e,observed=f.sample(f.solve(s,e.reference.xyz),e.receivers))
        e2=replace(e,id='second')
        splits=dict(training=[e.id,e2.id],validation=[],test=[])
        by_id={event.id:event for event in (e,e2)}
        seen=[]
        def fake_search(base,event,events,solver,config,folder,**kwargs):
            seen.append(event.id)
            return candidate(base,event,event.reference,{sid:0. for sid in event.stations},events,solver,config)
        with tempfile.TemporaryDirectory() as d,patch('incremental_eikonal_inversion.workflow.input_id',return_value='fixture'),\
                patch('incremental_eikonal_inversion.workflow.search',fake_search),\
                patch('incremental_eikonal_inversion.workflow.plots'):
            folder=Path(d)
            with patch('incremental_eikonal_inversion.workflow.affected_events',side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    run(folder,g,[e,e2],splits,f,c,pilot=False)
            saved,meta=load(folder/'training/checkpoint.hd5',g,c)
            self.assertEqual(len(saved.rays),2);self.assertEqual(meta['next_event'],1)
            self.assertIn('pending_discovery',meta)
            result=run(folder,g,[e,e2],splits,f,c,pilot=False)
            restored,meta=load(folder/'training/checkpoint.hd5',g,c)
            self.assertEqual(result['status'],'complete');self.assertEqual(len(restored.rays),4)
            self.assertEqual(seen,[e.id,e.id,e2.id,e2.id]) # locate + parameter search, neither repeated
            restored.validate()

if __name__=='__main__':
    unittest.main()
