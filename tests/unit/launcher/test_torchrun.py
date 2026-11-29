# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import sys
from unittest.mock import Mock

import pytest

from deepspeed.launcher import runner


@pytest.fixture
def launch(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith('SLURM_') or key in ('MASTER_ADDR', 'MASTER_PORT', 'RANK', 'NODE_RANK'):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, 'DLTS_HOSTFILE', str(tmp_path / 'hosts'))
    monkeypatch.setattr(runner, 'DEEPSPEED_ENVIRONMENT_PATHS', [str(tmp_path)])
    monkeypatch.setattr(runner, 'DEEPSPEED_ENVIRONMENT_NAME', '.deepspeed_env')
    popen = Mock()
    popen.return_value.returncode = 0
    monkeypatch.setattr(runner.subprocess, 'Popen', popen)
    accelerator = Mock()
    accelerator.device_count.return_value = 2
    accelerator.export_envs.return_value = []
    monkeypatch.setattr(runner, 'get_accelerator', lambda: accelerator)
    monkeypatch.setattr('deepspeed.launcher.multinode_runner.get_accelerator', lambda: accelerator)

    def run(*argv):
        runner.main(['--launcher', 'torchrun', *argv])
        return popen.call_args.args[0], popen.call_args.kwargs['env']

    return run


def test_local_torchrun(launch, monkeypatch, tmp_path):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '3,6')
    (tmp_path / '.deepspeed_env').write_text('TRAIN_LABEL=first run\n')
    cmd, env = launch('--module', '--launcher_args', '--max-restarts 1', 'my.train', '--label', 'two words')
    assert cmd[:3] == [sys.executable, '-m', 'torch.distributed.run']
    assert {'--nnodes=1', '--nproc-per-node=2', '--node-rank=0', '--master-addr=127.0.0.1'} <= set(cmd)
    assert cmd[-6:] == ['--module', '--max-restarts', '1', 'my.train', '--label', 'two words']
    assert env['CUDA_VISIBLE_DEVICES'] == os.environ['CUDA_VISIBLE_DEVICES'] == '3,6'
    assert env['TRAIN_LABEL'] == 'first run'


def test_torchrun_under_slurm(launch, monkeypatch):
    for key, value in {
            'SLURM_JOB_NUM_NODES': '4',
            'SLURM_STEP_NUM_NODES': '2',
            'SLURM_STEP_NUM_TASKS': '2',
            'SLURM_GPUS_ON_NODE': '4',
            'SLURM_NODEID': '1',
            'MASTER_ADDR': 'worker0',
            'MASTER_PORT': '31000'
    }.items():
        monkeypatch.setenv(key, value)
    cmd, _ = launch('train.py')
    assert {'--nnodes=2', '--nproc-per-node=4', '--node-rank=1', '--master-addr=worker0',
            '--master-port=31000'} <= set(cmd)


def test_torchrun_explicit_topology(launch, monkeypatch):
    monkeypatch.setenv('MASTER_PORT', '31999')
    monkeypatch.setenv('NODE_RANK', '0')
    cmd, _ = launch('--no_ssh', '--num_nodes', '2', '--num_gpus', '3', '--node_rank', '1', '--master_addr', 'head',
                    '--master_port', '29500', '--no_python', './worker')
    assert {'--nnodes=2', '--nproc-per-node=3', '--node-rank=1', '--master-addr=head',
            '--master-port=29500'} <= set(cmd)
    assert cmd[-2:] == ['--no-python', './worker']


def test_torchrun_hostfile(launch, tmp_path, monkeypatch):
    (tmp_path / 'hosts').write_text('head slots=4\nworker slots=4\n')
    monkeypatch.setenv('NODE_RANK', '1')
    cmd, _ = launch('train.py')
    assert {'--nnodes=2', '--nproc-per-node=4', '--node-rank=1', '--master-addr=head'} <= set(cmd)


@pytest.mark.parametrize('flags, message', [
    (['--num_nodes', '2'], 'node_rank'),
    (['--num_nodes', '2', '--node_rank', '0'], 'master_addr'),
    (['--num_nodes', '2', '--node_rank', '2'], 'node_rank'),
    (['--num_gpus', '0'], 'worker'),
    (['--include', 'localhost:1'], 'visible'),
])
def test_invalid_torchrun_topology(launch, flags, message):
    with pytest.raises(ValueError, match=message):
        launch(*flags, 'train.py')


def test_torchrun_rejects_multiple_slurm_tasks_per_node(launch, monkeypatch):
    monkeypatch.setenv('SLURM_STEP_NUM_TASKS', '8')
    monkeypatch.setenv('SLURM_STEP_NUM_NODES', '2')
    with pytest.raises(ValueError, match='one Slurm task per node'):
        launch('train.py')
