#!/bin/bash

set -x

python -m unittest test.test_cpu.main test.test_cpu.test_bisect_regression_detector
