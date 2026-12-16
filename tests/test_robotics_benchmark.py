import csv, tempfile, unittest
from pathlib import Path
from unittest import mock
import torch
from scripts.src.benchmark_support import (
    METHODS,
    aggregate,
    central_dp_aggregate,
    clip_client_update,
    local_dp_epsilon,
    local_dp_update,
    mask_client_update,
    privacy_mode,
    secure_aggregate_masked,
    trainer_options,
)
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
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
        self.assertIn('dueling_ddqn_fedavg_cdp', METHODS)
        self.assertIn('dueling_ddqn_fedavg_secagg', METHODS)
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

    def test_central_dp_clips_contributions_before_noising_the_average(self):
        reference={'a':torch.zeros(1)}
        models=[{'a':torch.tensor([value])} for value in (0.6,0.8,0.0)]
        rng=mock.Mock()
        rng.gauss.side_effect=lambda _mean,std:std
        result=central_dp_aggregate(models,[1,1,1],reference,1.0,1.0,rng)
        self.assertTrue(torch.allclose(result['a'],torch.tensor([1.1333333]),atol=1e-6))

    def test_secure_aggregation_cancels_pairwise_masks_and_preserves_fedavg(self):
        private_keys={name:X25519PrivateKey.generate() for name in ('robot_1','robot_2','robot_3')}
        public_keys={
            name:key.public_key().public_bytes_raw()
            for name,key in private_keys.items()
        }
        reference={'a':torch.tensor([1.0,-1.0])}
        deltas=(
            torch.tensor([0.1,-0.2]),
            torch.tensor([-0.05,0.3]),
            torch.tensor([0.2,0.1]),
        )
        counts=(2,3,4)
        masked=[
            mask_client_update(
                {'a':reference['a']+delta},
                reference,
                count,
                name,
                1,
                private_keys[name],
                public_keys,
            )
            for name,delta,count in zip(('robot_1','robot_2','robot_3'),deltas,counts)
        ]
        result=secure_aggregate_masked(masked,counts,reference)
        expected=reference['a']+sum(delta*count for delta,count in zip(deltas,counts))/sum(counts)
        self.assertTrue(torch.allclose(result['a'],expected,atol=1e-6))

    def test_privacy_modes_distinguish_local_central_and_secure_aggregation(self):
        self.assertEqual(privacy_mode('dueling_ddqn_fedavg_dp'),'local_dp')
        self.assertEqual(privacy_mode('dueling_ddqn_fedavg_cdp'),'central_dp')
        self.assertEqual(privacy_mode('dueling_ddqn_fedavg_secagg'),'secure_aggregation')
        self.assertEqual(privacy_mode('dueling_ddqn_fedavg'),'none')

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
