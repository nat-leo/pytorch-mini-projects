# PyTorch Neural Nets Mini-Playground

A set of four small, self-contained PyTorch notebooks that walk from tensors and autograd through simple linear models to a slightly more production-like training loop. They are designed to be run in order, but each stands alone.

## Notebooks

- **tensors-and-autograds.ipynb** – Creates basic tensors, enables `requires_grad`, and walks through how gradients accumulate when you call `.backward()` multiple times.
- **tiny-neural-net.ipynb** – Fits a 1D linear regression model (`nn.Linear`) on synthetic data using a hand-rolled training loop with stochastic gradient descent.
- **prod-tiny-neural-net.ipynb** – Refines the tiny net example with train/validation splits, `TensorDataset`, `DataLoader`, and a reusable epoch runner to resemble a minimal production pattern.
- **linear-vs-quadratic.ipynb** – Compares a linear model to a quadratic feature model on synthetic data; toggle `IS_QUADRATIC` to switch targets and see which architecture matches the underlying relationship.

## How to run

1. Create an environment with Python 3.10+.
2. Install dependencies (PyTorch + Jupyter):
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   pip install jupyter
   ```
3. Launch Jupyter and open any notebook:
   ```bash
   jupyter notebook
   ```

## Notes
- All notebooks use CPU only and set a manual random seed for reproducibility.
- Datasets are synthetic, so nothing needs to be downloaded.
- The code aims to stay minimal; adjust learning rates/epochs inline to experiment.
