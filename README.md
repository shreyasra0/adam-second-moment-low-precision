# Rounding Error in Adam's Second Moment at Low Precision

This repository has the code for the paper "Rounding Error in Adam's Second Moment at Low Precision". It tests what happens to Adam's second moment `v` when it is stored in bf16 or fp16, especially for experts in a mixture-of-experts model that go quiet for long stretches. The number formats are simulated in NumPy.


## Dependencies and Installation

The code needs Python 3 with NumPy and Matplotlib. It was tested with Python 3.13, NumPy 2.5.5 and Matplotlib 3.11.2. Everything runs on a CPU, and the seeds are fixed, so every run gives the same results.

To install the packages in a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

On Windows, activate the environment with `.venv\Scripts\activate` instead.


## Getting Started

Run all the experiments with:

    bash RUNME.sh

This makes six PDF figures in the `figures` folder. Existing figures will be overwritten.

The files are:

* `project.py`: rounds numbers to bf16, fp16 or fp32 and runs the `v` update
* `toy_moe.py`: the small mixture-of-experts model for Experiment 4
* `run_experiments.py`: runs Experiments 0 to 5 and saves the figures
* `RUNME.sh`: runs `run_experiments.py`
* `requirements.txt`: the Python packages needed

The experiments are:

0. Checks the rounding code against NumPy's float16 and float32
1. A burst of large gradients, then silence
2. Steady gradients, then a long silence
3. Random token counts per step
4. The toy mixture-of-experts model
5. Very small gradients


## Author

Shreyas Rao
* affiliation: New York University (USA)
* email: sr8256@nyu.edu