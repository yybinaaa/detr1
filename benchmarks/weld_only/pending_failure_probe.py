#!/usr/bin/env python
import importlib.util
from pathlib import Path
p=Path(__file__).with_name('train.py');spec=importlib.util.spec_from_file_location('pending_failure_adapter',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def expected_failure(*args):raise RuntimeError('Intentional smoke-only failure after training-state save, before evaluation')
m.evaluate=expected_failure
m.main()
