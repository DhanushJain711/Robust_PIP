# Comprehensive Training Script for Robust PIP Model

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
import time
import json
from datetime import datetime
import os
from tqdm import tqdm

from robust_rnn import create_robust_pip_model
from config import joint_set


class ComprehensiveTrainer:

    def __init__(self, noise_std=0.1, device='cpu', learning_rate=1e-5):
        self.noise_std = noise_std
        self.device = device
        self.learning_rate = learning_rate

        # Create model
        self.model = create_robust_pip_model(noise_std=noise_std)
        self.model.to(device)

        # Only train initialization networks
        self.trainable_params = []
        self.trainable_params.extend(list(self.model.rnn1.init_net.parameters()))
        self.trainable_params.extend(list(self.model.rnn4.init_net.parameters()))

        # Optimizer with learning rate scheduling
        self.optimizer = optim.Adam(self.trainable_params, lr=learning_rate, weight_decay=1e-6)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', patience=10, factor=0.8)
        self.criterion = nn.MSELoss()

        # Training history
        self.train_losses = []
        self.val_losses = []
        self.robustness_history = []
        self.learning_rates = []

    def create_synthetic_dataset(self, num_samples=800, seq_length=40):
        # Generate realistic motion patterns
        sequences = []
        for i in range(num_samples):
            # Create more structured IMU patterns
            base_motion = torch.sin(torch.linspace(0, 4*np.pi, seq_length)).unsqueeze(1)
            noise_pattern = torch.randn(seq_length, 72) * 0.1
            structured_motion = base_motion.repeat(1, 72) + noise_pattern
            sequences.append(structured_motion)
        sequences = torch.stack(sequences)

        # Generate realistic joint patterns
        leaf_joints = torch.randn(num_samples, joint_set.n_leaf * 3) * 0.5
        joint_vels = torch.randn(num_samples, 24 * 3) * 0.3

        dataset = TensorDataset(sequences, leaf_joints, joint_vels)
        return dataset

    def create_augmented_batch(self, batch, noise_augmentation_factor=3):
        #Create noise augmented training batch
        augmented_batch = []

        for seq, lj, jv in batch:
            # Original sample
            augmented_batch.append((seq, lj, jv))

            # Create multiple noisy variants
            for _ in range(noise_augmentation_factor):
                # Vary noise levels for robustness
                local_noise_std = self.noise_std * (0.5 + torch.rand(1).item())

                lj_noise = torch.normal(0, local_noise_std, size=lj.shape)
                jv_noise = torch.normal(0, local_noise_std * 0.5, size=jv.shape)

                # Add pose variations 
                if len(lj) >= 9:  # Ensure we have enough elements for 3D operations
                    pose_noise = torch.normal(0, local_noise_std * 0.1, size=lj.shape)
                    noisy_lj = lj + lj_noise + pose_noise
                else:
                    noisy_lj = lj + lj_noise

                noisy_jv = jv + jv_noise
                augmented_batch.append((seq, noisy_lj, noisy_jv))

        return augmented_batch

    def compute_advanced_loss(self, outputs, batch_size):
        #Compute loss metrics
        leaf_joint, full_joint, global_6d_pose, joint_velocity, contact = outputs

        total_loss = 0.0
        loss_components = {}

        # Consistency loss between clean and noisy samples
        if len(leaf_joint) >= 4:  
            clean_outputs = []
            noisy_outputs = []

            for i in range(0, len(leaf_joint), 4):
                if i < len(leaf_joint):
                    clean_outputs.append(leaf_joint[i])
                    # Collect corresponding noisy variants
                    for j in range(1, 4):
                        if i + j < len(leaf_joint):
                            noisy_outputs.append(leaf_joint[i + j])

            if clean_outputs and noisy_outputs:
                consistency_loss = 0
                for clean_out in clean_outputs:
                    for noisy_out in noisy_outputs:
                        if clean_out.shape == noisy_out.shape:
                            consistency_loss += self.criterion(noisy_out, clean_out.detach())

                consistency_loss /= (len(clean_outputs) * len(noisy_outputs))
                total_loss += consistency_loss * 0.7
                loss_components['consistency'] = consistency_loss.item()

        #Smoothness loss on joint velocities
        if len(joint_velocity) > 0:
            smoothness_loss = 0
            for jv_seq in joint_velocity:
                if len(jv_seq) > 1:
                    jv_diff = jv_seq[1:] - jv_seq[:-1]
                    smoothness_loss += torch.mean(jv_diff ** 2)

            smoothness_loss /= len(joint_velocity)
            total_loss += smoothness_loss * 0.2
            loss_components['smoothness'] = smoothness_loss.item()

        #Regularization loss
        reg_loss = 0
        for param in self.trainable_params:
            reg_loss += torch.sum(param ** 2)

        reg_loss *= 1e-6
        total_loss += reg_loss
        loss_components['regularization'] = reg_loss.item()

        #Fallback loss if others fail
        if total_loss == 0:
            target = torch.zeros_like(leaf_joint[0])
            total_loss = self.criterion(leaf_joint[0], target)
            loss_components['fallback'] = total_loss.item()

        return total_loss, loss_components

    def train_epoch(self, dataloader, val_dataloader=None):
        # Train for one epoch with validation
        self.model.train()
        self.model.set_training_mode(training=True, noise_std=self.noise_std)

        total_loss = 0.0
        total_components = {'consistency': 0, 'smoothness': 0, 'regularization': 0}
        num_batches = 0

        progress_bar = tqdm(dataloader, desc=f"Training (σ={self.noise_std})")

        for batch_idx, (sequences, leaf_joints, joint_vels) in enumerate(progress_bar):
            batch = [(sequences[i], leaf_joints[i], joint_vels[i])
                    for i in range(sequences.shape[0])]

            # Create augmented batch
            augmented_batch = self.create_augmented_batch(batch, noise_augmentation_factor=3)

            self.optimizer.zero_grad()

            try:
                # Forward pass
                outputs = self.model(augmented_batch)

                # Compute advanced loss
                loss, loss_components = self.compute_advanced_loss(outputs, len(batch))

                loss.backward()

                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(self.trainable_params, max_norm=1.0)

                self.optimizer.step()

                total_loss += loss.item()
                for key, value in loss_components.items():
                    total_components[key] += value

                num_batches += 1

                # Update progress bar
                progress_bar.set_postfix({
                    'Loss': f'{loss.item():.6f}',
                    'Consistency': f'{loss_components.get("consistency", 0):.6f}'
                })

            except Exception as e:
                print(f"\n    Error in batch {batch_idx}: {e}")
                continue

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        avg_components = {k: v / num_batches for k, v in total_components.items()} if num_batches > 0 else {}

        self.train_losses.append(avg_loss)
        self.learning_rates.append(self.optimizer.param_groups[0]['lr'])

        # Validation
        val_loss = 0.0
        if val_dataloader is not None:
            val_loss = self.validate(val_dataloader)
            self.val_losses.append(val_loss)
            self.scheduler.step(val_loss)

        return avg_loss, avg_components, val_loss

    def validate(self, val_dataloader):
        # Perform validation
        self.model.eval()
        self.model.set_training_mode(training=False)

        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for sequences, leaf_joints, joint_vels in val_dataloader:
                batch = [(sequences[i], leaf_joints[i], joint_vels[i])
                        for i in range(sequences.shape[0])]

                try:
                    outputs = self.model(batch)
                    # Simple validation loss
                    if len(outputs[0]) > 0:
                        target = torch.zeros_like(outputs[0][0])
                        loss = self.criterion(outputs[0][0], target)
                        total_loss += loss.item()
                        num_batches += 1

                except Exception as e:
                    continue

        return total_loss / num_batches if num_batches > 0 else 0.0

    def evaluate_comprehensive_robustness(self, eval_dataloader, test_noise_levels):
        # Stastical evaluation of robustness
        self.model.eval()

        results = {noise: {'mse': [], 'mae': [], 'max_error': [], 'std_dev': []}
                  for noise in test_noise_levels}

        with torch.no_grad():
            progress_bar = tqdm(eval_dataloader, desc="Evaluating robustness")

            for batch_idx, (sequences, leaf_joints, joint_vels) in enumerate(progress_bar):
                if batch_idx >= 50:
                    break

                clean_batch = [(sequences[i], leaf_joints[i], joint_vels[i])
                              for i in range(sequences.shape[0])]

                # Get clean outputs
                self.model.set_training_mode(training=False)
                clean_outputs = self.model(clean_batch)
                clean_leaf = [out for out in clean_outputs[0]]

                # Test each noise level with multiple samples
                for noise_std in test_noise_levels:
                    noise_samples = 5  

                    for sample_idx in range(noise_samples):
                        noisy_batch = []
                        for seq, lj, jv in clean_batch:
                            if noise_std > 0:
                                lj_noise = torch.normal(0, noise_std, size=lj.shape)
                                jv_noise = torch.normal(0, noise_std * 0.5, size=jv.shape)
                                noisy_lj = lj + lj_noise
                                noisy_jv = jv + jv_noise
                            else:
                                noisy_lj, noisy_jv = lj, jv
                            noisy_batch.append((seq, noisy_lj, noisy_jv))

                        # Get noisy outputs
                        try:
                            noisy_outputs = self.model(noisy_batch)
                            noisy_leaf = [out for out in noisy_outputs[0]]

                            # Compute detailed metrics
                            for clean_out, noisy_out in zip(clean_leaf, noisy_leaf):
                                if clean_out.shape == noisy_out.shape:
                                    diff = clean_out - noisy_out
                                    mse = torch.mean(diff ** 2).item()
                                    mae = torch.mean(torch.abs(diff)).item()
                                    max_err = torch.max(torch.abs(diff)).item()
                                    std_dev = torch.std(diff).item()

                                    results[noise_std]['mse'].append(mse)
                                    results[noise_std]['mae'].append(mae)
                                    results[noise_std]['max_error'].append(max_err)
                                    results[noise_std]['std_dev'].append(std_dev)

                        except Exception as e:
                            continue

        # Aggregate with statistical measures
        aggregated = {}
        for noise_std, metrics in results.items():
            if metrics['mse']:
                aggregated[noise_std] = {
                    'mse_mean': np.mean(metrics['mse']),
                    'mse_std': np.std(metrics['mse']),
                    'mae_mean': np.mean(metrics['mae']),
                    'mae_std': np.std(metrics['mae']),
                    'max_error_mean': np.mean(metrics['max_error']),
                    'max_error_std': np.std(metrics['max_error']),
                    'output_std_mean': np.mean(metrics['std_dev']),
                    'num_samples': len(metrics['mse'])
                }

                print(f"  Noise σ = {noise_std:.2f}: "
                      f"MSE = {aggregated[noise_std]['mse_mean']:.6f} ± {aggregated[noise_std]['mse_std']:.6f}, "
                      f"Samples = {aggregated[noise_std]['num_samples']}")

        return aggregated

    def train_comprehensive(self, num_epochs=50, batch_size=6, eval_every=10):
        # Full training protocol
        print(f"  Epochs: {num_epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Evaluation every: {eval_every} epochs")

        # Create datasets
        train_dataset = self.create_synthetic_dataset(
            num_samples=1200, seq_length=35,
        )
        val_dataset = self.create_synthetic_dataset(
            num_samples=300, seq_length=35, 
        )
        eval_dataset = self.create_synthetic_dataset(
            num_samples=200, seq_length=30,
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)
        eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, drop_last=True)

        test_noise_levels = [0.0, 0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2, 0.25]

        start_time = time.time()
        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            epoch_start = time.time()

            # Training
            train_loss, loss_components, val_loss = self.train_epoch(train_loader, val_loader)

            epoch_time = time.time() - epoch_start
            elapsed_total = time.time() - start_time
            eta = (elapsed_total / (epoch + 1)) * (num_epochs - epoch - 1)

            print(f"\nEpoch {epoch + 1}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train Loss: {train_loss:.6f}")
            print(f"  Val Loss: {val_loss:.6f}")
            print(f"  LR: {self.learning_rates[-1]:.2e}")
            print(f"  Loss Components: {loss_components}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(),
                          f'/Users/dhanush/Documents/GEOML/PIP/best_model_noise_{self.noise_std:.3f}.pt')

            # Periodic comprehensive evaluation
            if (epoch + 1) % eval_every == 0 or epoch == num_epochs - 1:
                print(f"\n  Running comprehensive robustness evaluation...")
                eval_results = self.evaluate_comprehensive_robustness(eval_loader, test_noise_levels)
                self.robustness_history.append({
                    'epoch': epoch + 1,
                    'results': eval_results
                })

        return self.robustness_history[-1]['results'] if self.robustness_history else {}

def run_comprehensive_study():
    # Run noise comprehensive study at different noise levels

    # Test 5 different training noise levels for comprehensive analysis
    training_noise_levels = [0.03, 0.07, 0.1, 0.13, 0.17]
    all_results = {}
    training_times = {}

    total_start_time = time.time()

    for i, noise_std in enumerate(training_noise_levels):
        print(f"\n{'='*25} Model {i+1}/5: Training σ = {noise_std} {'='*25}")

        trainer = ComprehensiveTrainer(
            noise_std=noise_std,
            device='cpu',
            learning_rate=2e-5 
        )
        model_start_time = time.time()

        epochs_per_model = 35 
        results = trainer.train_comprehensive(
            num_epochs=epochs_per_model,
            batch_size=6,
            eval_every=8
        )

        model_time = time.time() - model_start_time
        training_times[noise_std] = model_time

        all_results[noise_std] = {
            'robustness_results': results,
            'training_losses': trainer.train_losses,
            'val_losses': trainer.val_losses,
            'robustness_history': trainer.robustness_history,
            'learning_rates': trainer.learning_rates,
            'training_time': model_time
        }

    total_time = time.time() - total_start_time

    # Generate comprehensive analysis
    create_plots(all_results)
    save_comprehensive_results(all_results, total_time)

def create_plots(all_results):
   # Generate plots for comprehensive analysis
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    colors = plt.cm.viridis(np.linspace(0, 1, len(all_results)))
    test_noises = [0.0, 0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2, 0.25]

    # Plot 1: MSE Robustness Curves with Error Bars
    ax1 = fig.add_subplot(gs[0, 0])
    for i, (train_noise, results) in enumerate(all_results.items()):
        robustness = results['robustness_results']
        mse_means = [robustness.get(tn, {}).get('mse_mean', np.nan) for tn in test_noises]
        mse_stds = [robustness.get(tn, {}).get('mse_std', 0) for tn in test_noises]

        ax1.errorbar(test_noises, mse_means, yerr=mse_stds,
                    color=colors[i], marker='o', linewidth=2, capsize=3,
                    label=f'Train σ = {train_noise}')

    ax1.set_xlabel('Test Noise Level σ')
    ax1.set_ylabel('MSE (mean ± std)')
    ax1.set_title('MSE Robustness with Uncertainty')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')

    # Plot 2: MAE Robustness Curves
    ax2 = fig.add_subplot(gs[0, 1])
    for i, (train_noise, results) in enumerate(all_results.items()):
        robustness = results['robustness_results']
        mae_means = [robustness.get(tn, {}).get('mae_mean', np.nan) for tn in test_noises]
        mae_stds = [robustness.get(tn, {}).get('mae_std', 0) for tn in test_noises]

        ax2.errorbar(test_noises, mae_means, yerr=mae_stds,
                    color=colors[i], marker='s', linewidth=2, capsize=3,
                    label=f'Train σ = {train_noise}')

    ax2.set_xlabel('Test Noise Level σ')
    ax2.set_ylabel('MAE (mean ± std)')
    ax2.set_title('MAE Robustness with Uncertainty')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')

    # Plot 3: Training and Validation Loss Curves
    ax3 = fig.add_subplot(gs[0, 2])
    for i, (train_noise, results) in enumerate(all_results.items()):
        epochs = range(1, len(results['training_losses']) + 1)
        ax3.plot(epochs, results['training_losses'],
                color=colors[i], linewidth=2, label=f'Train σ = {train_noise}')
        if results['val_losses']:
            ax3.plot(epochs, results['val_losses'],
                    color=colors[i], linewidth=1, linestyle='--', alpha=0.7)

    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Loss')
    ax3.set_title('Training Curves (solid) & Validation (dashed)')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)

    # Plot 4: Optimal Training Noise Analysis
    ax4 = fig.add_subplot(gs[1, 0])
    train_noises = list(all_results.keys())
    performance_metrics = []

    for train_noise in train_noises:
        robustness = all_results[train_noise]['robustness_results']
        # Average performance across test noise levels 0.1 to 0.2
        avg_mse = np.mean([robustness.get(tn, {}).get('mse_mean', np.nan)
                          for tn in [0.1, 0.15, 0.2] if not np.isnan(robustness.get(tn, {}).get('mse_mean', np.nan))])
        performance_metrics.append(avg_mse)

    ax4.plot(train_noises, performance_metrics, 'ro-', linewidth=3, markersize=8)
    ax4.set_xlabel('Training Noise Level σ')
    ax4.set_ylabel('Average MSE (test σ ∈ [0.1, 0.2])')
    ax4.set_title('Optimal Training Noise Analysis')
    ax4.grid(True, alpha=0.3)

    # Plot 5: Learning Rate Evolution
    ax5 = fig.add_subplot(gs[1, 1])
    for i, (train_noise, results) in enumerate(all_results.items()):
        if results['learning_rates']:
            epochs = range(1, len(results['learning_rates']) + 1)
            ax5.plot(epochs, results['learning_rates'],
                    color=colors[i], linewidth=2, label=f'σ = {train_noise}')

    ax5.set_xlabel('Epoch')
    ax5.set_ylabel('Learning Rate')
    ax5.set_title('Learning Rate Scheduling')
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)
    ax5.set_yscale('log')

    # Plot 6: Robustness Evolution During Training
    ax6 = fig.add_subplot(gs[1, 2])
    for i, (train_noise, results) in enumerate(all_results.items()):
        history = results['robustness_history']
        if history:
            eval_epochs = [h['epoch'] for h in history]
            # Track MSE at test noise = 0.15 over training
            mse_at_015 = [h['results'].get(0.15, {}).get('mse_mean', np.nan) for h in history]
            ax6.plot(eval_epochs, mse_at_015,
                    color=colors[i], marker='o', linewidth=2, label=f'σ = {train_noise}')

    ax6.set_xlabel('Epoch')
    ax6.set_ylabel('MSE at Test σ = 0.15')
    ax6.set_title('Robustness Evolution During Training')
    ax6.legend(fontsize=9)
    ax6.grid(True, alpha=0.3)

    # Plot 7: Distribution of Errors
    ax7 = fig.add_subplot(gs[2, :])

    # Create heatmap of robustness across all training/test noise combinations
    train_noise_list = list(all_results.keys())
    test_noise_list = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]

    heatmap_data = np.zeros((len(train_noise_list), len(test_noise_list)))

    for i, train_noise in enumerate(train_noise_list):
        for j, test_noise in enumerate(test_noise_list):
            mse = all_results[train_noise]['robustness_results'].get(test_noise, {}).get('mse_mean', np.nan)
            heatmap_data[i, j] = mse if not np.isnan(mse) else 0

    im = ax7.imshow(heatmap_data, cmap='viridis', aspect='auto')
    ax7.set_xticks(range(len(test_noise_list)))
    ax7.set_xticklabels([f'{tn:.2f}' for tn in test_noise_list])
    ax7.set_yticks(range(len(train_noise_list)))
    ax7.set_yticklabels([f'{tn:.2f}' for tn in train_noise_list])
    ax7.set_xlabel('Test Noise Level σ')
    ax7.set_ylabel('Training Noise Level σ')
    ax7.set_title('MSE Heatmap: Training vs Test Noise')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax7)
    cbar.set_label('MSE')

    plt.suptitle('Comprehensive Robust PIP Analysis', fontsize=16, fontweight='bold')

    filename = '/Users/dhanush/Documents/GEOML/PIP/comprehensive_analysis.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()


def save_comprehensive_results(all_results, total_time):
    # Save detailed comprehensive results to JSON
    json_results = {
        'experiment_metadata': {
            'timestamp': datetime.now().isoformat(),
            'total_time_minutes': total_time / 60,
            'experiment_type': 'comprehensive_30min_study',
            'num_models': len(all_results),
            'training_noise_levels': [float(k) for k in all_results.keys()],
            'test_noise_levels': [0.0, 0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2, 0.25]
        },
        'models': {}
    }

    for train_noise, results in all_results.items():
        json_results['models'][str(train_noise)] = {
            'training_time_minutes': results['training_time'] / 60,
            'final_training_loss': results['training_losses'][-1] if results['training_losses'] else None,
            'final_validation_loss': results['val_losses'][-1] if results['val_losses'] else None,
            'best_validation_loss': min(results['val_losses']) if results['val_losses'] else None,
            'robustness_results': {
                str(test_noise): {
                    key: float(value) if not isinstance(value, (list, dict)) else value
                    for key, value in metrics.items()
                }
                for test_noise, metrics in results['robustness_results'].items()
            },
            'training_curve': [float(loss) for loss in results['training_losses']],
            'validation_curve': [float(loss) for loss in results['val_losses']],
            'learning_rate_schedule': [float(lr) for lr in results['learning_rates']],
            'robustness_evolution': results['robustness_history']
        }

    filename = '/Users/dhanush/Documents/GEOML/PIP/comprehensive_results.json'
    with open(filename, 'w') as f:
        json.dump(json_results, f, indent=2)

if __name__ == '__main__':
    run_comprehensive_study()