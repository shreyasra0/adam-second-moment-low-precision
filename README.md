# Low-precision Adam second moment in mixture-of-experts training

This project tests what happens to Adam's second moment `v` when it is stored in bf16 or fp16, especially for experts that go quiet for long stretches. The number formats are simulated in NumPy.

## Run it

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    bash RUNME.sh

This makes six PDF figures in `figures/`. The seeds are fixed, so every run gives the same results. On Windows, activate the environment with `.venv\Scripts\activate` instead.

## What is here

- `project.py`: rounds numbers to bf16, fp16 or fp32 and runs the `v` update
- `toy_moe.py`: the small mixture-of-experts model for Experiment 4
- `run_experiments.py`: runs Experiments 0 to 5 and saves the figures
- `RUNME.sh`: runs `run_experiments.py`
- `requirements.txt`: NumPy and Matplotlib

## Experiments

0. Checks the rounding code against NumPy's float16 and float32
1. A burst of large gradients, then silence
2. Steady gradients, then a long silence
3. Random token counts per step
4. The toy mixture-of-experts model
5. Very small gradients