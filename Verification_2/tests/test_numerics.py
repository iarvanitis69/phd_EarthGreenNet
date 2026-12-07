"""Masking, analytic derivatives, shared inputs, starts and rank constraints."""
from __future__ import annotations

from dataclasses import fields,replace
from pathlib import Path
import unittest

import numpy as np
import yaml

from Verification_2.data import load_known,make_cases,make_initializations,KnownData
from Verification_2.backend import Objective,reference,library
from Verification_2.diagnostics import physical_jacobian,rank_diagnostics

ROOT=Path(__file__).resolve().parents[1]


class NumericalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=yaml.safe_load((ROOT/'config.yaml').read_text())
        cls.known=load_known(ROOT.parent/cls.config['source_run'])
        cls.cases=make_cases(cls.known,cls.config)
        cls.starts,cls.physical=make_initializations(cls.known,cls.config)
        library()

    def test_exact_frozen_inputs_and_twenty_starts(self):
        self.assertNotIn('truth',{f.name for f in fields(KnownData)})
        self.assertEqual(self.known.grid.shape,(40,40,10))
        self.assertEqual(self.starts[0].shape,(20,401))
        self.assertEqual(len(np.unique(self.starts[0][:,-1])),20)
        for noise in self.config['noise_ms']:
            objective=Objective(self.known.problem(noise),self.cases[0]['mask'])
            for i,initial in enumerate(self.starts[noise]):
                original=initial.copy();objective(initial)
                np.testing.assert_array_equal(initial,original)
                np.testing.assert_allclose(objective.hypotheses,self.physical[i],rtol=0,atol=1e-11)
                self.assertTrue(all(r.contains(h) for r,h in zip(self.known.regions[noise],objective.hypotheses)))

    def test_station_masks_and_full_network_deduplication(self):
        self.assertEqual(len(self.cases),19)
        self.assertEqual(sum(c['station_count']==10 for c in self.cases),1)
        for case in self.cases:
            np.testing.assert_array_equal(case['mask'].sum(axis=1),case['counts'])
            self.assertTrue(((case['counts']>=2)&(case['counts']<=10)).all())
            if case['station_count']!='variable':
                self.assertEqual(case['mask'].sum(),100*case['station_count'])
        self.assertFalse(np.array_equal(self.cases[0]['mask'],next(c['mask'] for c in self.cases if c['id']=='clustered_2')))
        again=make_cases(self.known,self.config)
        for a,b in zip(self.cases,again):np.testing.assert_array_equal(a['mask'],b['mask'])

    def test_cpp_matches_independent_numpy_reference(self):
        p=self.known.problem(20)
        for mask in (self.cases[0]['mask'],self.cases[-1]['mask'],np.ones((100,10),bool)):
            for x in (self.starts[20][0],self.starts[20][1],self.starts[20][7]):
                objective=Objective(p,mask);a,g=objective(x);b,j,h=reference(p,mask,x)
                np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10)
                np.testing.assert_allclose(g,j,rtol=2e-9,atol=1e-9)
                np.testing.assert_allclose(objective.hypotheses,h,rtol=0,atol=1e-12)
                fixed=Objective(p,mask,5.23);a,g=fixed(x[:-1]);b,j,h=reference(p,mask,x[:-1],5.23)
                np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10)
                np.testing.assert_allclose(g,j,rtol=2e-9,atol=1e-9)

    def test_analytic_gradient_finite_differences(self):
        p=self.known.problem(50);rng=np.random.default_rng(42)
        for mask in (self.cases[0]['mask'],self.cases[-1]['mask']):
            objective=Objective(p,mask);x=self.starts[50][2].copy();value,g=objective(x);eps=2e-6
            for axis in (0,1,2,3,155,201,399,400):
                delta=np.eye(401)[axis]*eps
                fd=(objective(x+delta)[0]-objective(x-delta)[0])/(2*eps)
                np.testing.assert_allclose(g[axis],fd,rtol=1e-4,atol=2e-5)
            for _ in range(5):
                direction=rng.normal(size=401);direction/=np.linalg.norm(direction)
                fd=(objective(x+eps*direction)[0]-objective(x-eps*direction)[0])/(2*eps)
                np.testing.assert_allclose(g@direction,fd,rtol=1e-4,atol=2e-5)

    def test_excluded_arrivals_cannot_affect_objective_or_gradient(self):
        problem=self.known.problem(100);mask=self.cases[0]['mask'];x=self.starts[100][4]
        altered=problem.observed.copy();altered[~mask]+=12345.
        other=replace(problem,observed=altered)
        value,gradient=Objective(problem,mask)(x)
        changed,jac=Objective(other,mask)(x)
        self.assertEqual(value,changed);np.testing.assert_array_equal(gradient,jac)

    def test_physical_jacobian_and_missing_null_singular_values(self):
        mask=self.cases[0]['mask'];h=self.physical[1];v=self.starts[0][1,-1]
        j=physical_jacobian(h,self.known.stations,mask,v)
        self.assertEqual(j.shape,(200,401));eps=1e-5
        def predictions(q,speed):
            return (q[:,3,None]+np.linalg.norm(q[:,None,:3]-self.known.stations[None],axis=2)/speed)[mask]
        for column in (0,1,2,3,120,399,400):
            plus=h.copy();minus=h.copy();vp=vm=v
            if column==400:vp+=eps;vm-=eps
            else:plus.flat[column]+=eps;minus.flat[column]-=eps
            fd=(predictions(plus,vp)-predictions(minus,vm))/(2*eps)
            np.testing.assert_allclose(j[:,column],fd,rtol=1e-5,atol=3e-8)
        summary,s,scaled,_=rank_diagnostics(h,self.known.stations,mask,v,self.known.regions[0],1e-8)
        self.assertEqual(len(s),401);self.assertLessEqual(summary['numerical_rank'],200)
        self.assertGreaterEqual(summary['nullity'],201)
        np.testing.assert_array_equal(s[200:],np.zeros(201))


if __name__=='__main__':unittest.main()
