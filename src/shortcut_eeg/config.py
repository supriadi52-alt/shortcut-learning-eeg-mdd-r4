"""Configuration: dataset locations and output folders, read from a YAML file."""
import argparse
import os

import yaml

DATASETS = ['HUSM', 'MODMA', 'PREDCT']

# one output folder per step; later steps read the outputs of earlier ones from here
STEP_DIRS = {
    'data': '01_data',
    'dataset_analyses': '02_dataset_analyses',
    'benchmark': '03_benchmark',
    'segment_long': '03b_segment_long',
    'cross_dataset': '04_cross_dataset',
    'figures_tables': '05_figures_tables',
}


def load_config(path):
    """Read the YAML configuration and resolve its paths relative to the file."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(path))
    resolve = lambda p: p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))
    cfg['data'] = {k: resolve(v) for k, v in cfg.get('data', {}).items()}
    cfg['output'] = resolve(cfg.get('output', 'outputs'))
    cfg.setdefault('quick', False)          # True only for the synthetic smoke test
    cfg.setdefault('workers', None)         # None = one worker per GPU (one on CPU)
    return cfg


def step_dir(cfg, step):
    """Output folder of one step of the pipeline."""
    return os.path.join(cfg['output'], STEP_DIRS[step])


def parser(description):
    """Command-line parser shared by the scripts."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--config', default='config.yaml', help='YAML file with the dataset paths (see config.example.yaml)')
    return p
