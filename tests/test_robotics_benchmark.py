import csv, tempfile, unittest
from pathlib import Path
from unittest import mock
import torch
from scripts.src.benchmark_support import (
    METHODS,
    aggregate,
    clip_client_update,
    local_dp_epsilon,
    local_dp_update,
    trainer_options,
)
from scripts.src.dqn import DuelingDQN
from scripts.src.trainer import DDQNTrainer
from scripts.run_benchmark import prepared_world, combine

class BenchmarkTests(unittest.TestCase):
    def test_dueling_federated_methods_are_registered(self):
        self.assertIn('dueling_ddqn_fedavg', METHODS)
        self.assertIn('dueling_ddqn_median', METHODS)
        self.assertIn('dueling_ddqn_fedavg_fault', METHODS)
        self.assertIn('dueling_ddqn_median_fault', METHODS)
        self.assertIn('ddqn_fedavg_dp', METHODS)
        self.assertIn('ddqn_median_dp', METHODS)
        self.assertIn('dueling_ddqn_fedavg_dp', METHODS)
        self.assertIn('dueling_ddqn_median_dp', METHODS)
        self.assertEqual(
            trainer_options('dueling_ddqn_fedavg'),
            {'double': True, 'dueling': True},
        )
        self.assertEqual(
            trainer_options('dueling_ddqn_median'),
            {'double': True, 'dueling': True},
        )
        for method in ('dueling_ddqn_fedavg', 'dueling_ddqn_median'):
            trainer = DDQNTrainer(**trainer_options(method))
            self.assertIsInstance(trainer.online, DuelingDQN)
        for method in ('dueling_ddqn_fedavg_fault', 'dueling_ddqn_median_fault'):
            self.assertTrue(trainer_options(method)['dueling'])

    def test_local_dp_clips_the_full_client_update(self):
        reference={'a':torch.zeros(2),'b':torch.zeros(1)}
        weights={'a':torch.tensor([3.,4.]),'b':torch.tensor([0.])}
        clipped=clip_client_update(weights,reference,1.0)
        norm=torch.sqrt(sum(value.square().sum() for value in clipped.values()))
        self.assertTrue(torch.allclose(norm,torch.tensor(1.0)))

    def test_local_dp_adds_gaussian_noise_after_clipping(self):
        reference={'a':torch.zeros(2)}
        weights={'a':torch.tensor([3.,4.])}
        with mock.patch('scripts.src.benchmark_support.random.SystemRandom') as rng:
            rng.return_value.gauss.side_effect=lambda _mean,std:std
            result=local_dp_update(weights,reference,1.0,0.5)
        self.assertTrue(torch.allclose(result['a'],torch.tensor([1.6,1.8])))

    def test_local_dp_accounting_penalizes_more_rounds_and_less_noise(self):
        baseline=local_dp_epsilon(3,1.0,1e-5)
        self.assertGreater(local_dp_epsilon(6,1.0,1e-5),baseline)
        self.assertLess(local_dp_epsilon(3,2.0,1e-5),baseline)

    def test_mean(self):
        m=[{'a':torch.tensor([float(i)])} for i in (1,2,9)]
        self.assertTrue(torch.allclose(aggregate(m,[1,2,1])['a'],torch.tensor([3.5])))
    def test_median(self):
        m=[{'a':torch.tensor([float(i)])} for i in (1,2,900)]
        self.assertTrue(torch.equal(aggregate(m,[1,1,1],median=True)['a'],torch.tensor([2.])))
    def test_nonfinite(self):
        m=[{'a':torch.tensor([float(i)])} for i in (1,2,float('nan'))]
        with self.assertRaises(ValueError): aggregate(m,[1,1,1])
    def test_world(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'test.wbt'
            original='WorldInfo {\n  randomSeed 42\n}\n'+'Robot { controller "frl_agent" }\n'*3+'Robot { controller "superviser" }\n'
            path.write_text(original); new=prepared_world(path,11)
            self.assertEqual(path.read_text(),original)
            self.assertIn('randomSeed 11',new.read_text()); self.assertEqual(new.read_text().count('"bench_agent"'),3)
            with self.assertRaises(FileExistsError): prepared_world(path,11)
    def test_combine(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            for i in range(1,4):
                (folder/f'robot_{i}.csv').write_text(f'robot,interaction,reward\nrobot_{i},1,0.2\nrobot_{i},2,0.3\n')
            combine([folder],folder/'train.csv',True,2,2)
            with (folder/'train.csv').open() as f: self.assertEqual(len(list(csv.DictReader(f))),6)
            with self.assertRaises(ValueError): combine([folder],folder/'invalid.csv',True,3,2)

if __name__=='__main__': unittest.main()
