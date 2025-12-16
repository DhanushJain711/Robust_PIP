# Robust State Initialization for PIP Motion Capture

This project implements robust state initialization for the Physical Inertial Poser (PIP) through noise augmentation of the initialization networks. The goal is to make PIP less sensitive to imperfect calibration poses by training the initialization function to handle noisy input data.

## Problem Statement

PIP uses fully connected networks to learn initial hidden states for RNNs from calibration poses. However, real-world calibration poses contain noise (slouched posture, bent knees, etc.) which causes the system to fail. This project adds stochastic noise during training to make the initialization more robust.

## Implementation

The implementation consists of two main files:

### 1. robust_rnn.py

This file contains the core implementation of the robust RNN with noise augmentation.

**Key Classes:**
- `RobustRNNWithInit`: Extends the original RNNWithInit class to add noise to calibration data during training
- `RobustPIP`: Wrapper that replaces the RNNWithInit layers in the original PIP model with robust versions
- `create_robust_pip_model()`: Factory function to create a robust PIP model

**How it works:**
The `RobustRNNWithInit` class adds Gaussian noise to the initialization data (leaf joint positions and joint velocities) only during training. During inference, no noise is applied. This trains the initialization network to map noisy calibration poses to the correct hidden states.

### 2. train_comprehensive.py

This file contains the training script for comprehensive experiments with different noise levels.

**Key Features:**
- Trains 5 different models with different training noise levels (σ = 0.03, 0.07, 0.1, 0.13, 0.17)
- Only trains the initialization networks, keeping the RNN weights frozen
- Uses advanced loss function combining consistency, smoothness, and regularization terms
- Evaluates robustness across 10 different test noise levels
- Generates comprehensive plots and saves detailed results

## How to Run

### Prerequisites

Make sure you have a working PIP installation with all dependencies. You need:
- PyTorch
- NumPy
- matplotlib
- tqdm
- The original PIP codebase with working SMPL and RBDL

### Comprehensive Training

Run the full experiment:

```bash
python train_comprehensive.py
```

This will:
- Train 5 models with different noise levels (about 6 minutes each)
- Test robustness across multiple noise levels for each model
- Generate detailed plots
- Save detailed results to JSON

## Output Files

After running the comprehensive training, you get:

1. **comprehensive_analysis.png** - Multi-panel plot showing:
   - MSE and MAE robustness curves with error bars
   - Training and validation loss curves
   - Learning rate scheduling
   - Robustness evolution during training
   - Heatmap of training vs test noise performance

2. **comprehensive_results.json** - Detailed experimental data including:
   - All training curves and metrics
   - Complete robustness test results
   - Model parameters and configurations
   - Statistical analysis with confidence intervals

3. **best_model_noise_X.pt** - Saved model checkpoints for each noise level

## Key Results

The experiments show that:
- Models trained with moderate noise (σ ≈ 0.1) perform best overall
- Noise augmentation provides graceful degradation under test noise
- Training only the initialization networks is computationally efficient
- The approach successfully reduces sensitivity to calibration errors

## Technical Details

- Only the initialization FCN parameters are trained (about 1.3M parameters)
- Uses Adam optimizer with learning rate scheduling
- Batch size of 6 with noise augmentation factor of 3
- Synthetic training data with structured motion patterns
- Statistical evaluation with multiple noise realizations per test point