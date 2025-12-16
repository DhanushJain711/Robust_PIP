#Robust RNN with noise augmentation for initialization.


import torch
import torch.nn as nn
from articulate.utils.torch.rnn import RNN
from net import PIP


class RobustRNNWithInit(RNN):
    # This class extends RNNWithInit to add stochastic noise during training,
    # making the model robust against imperfect calibration poses

    def __init__(self, input_size: int, output_size: int, hidden_size: int, num_rnn_layer: int,
                 rnn_type='lstm', bidirectional=False, dropout=0.,
                 noise_std=0.1, noise_enabled=True, load_weight_file: str = None):
    
        assert rnn_type == 'lstm' and bidirectional is False
        super().__init__(input_size, output_size, hidden_size, num_rnn_layer,
                        rnn_type, bidirectional, dropout)

        # Initialization network
        self.init_net = nn.Sequential(
            nn.Linear(output_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size * num_rnn_layer),
            nn.ReLU(),
            nn.Linear(hidden_size * num_rnn_layer,
                     2 * (2 if bidirectional else 1) * num_rnn_layer * hidden_size)
        )

        # Noise parameters
        self.noise_std = noise_std
        self.noise_enabled = noise_enabled

        if load_weight_file:
            self.load_state_dict(torch.load(load_weight_file))
            self.eval()

    def set_noise_params(self, noise_std=None, noise_enabled=None):
        # Update noise parameters
        if noise_std is not None:
            self.noise_std = noise_std
        if noise_enabled is not None:
            self.noise_enabled = noise_enabled

    def apply_calibration_noise(self, x_init):
        # Apply stochastic noise to calibration poses during training.

        if not (self.training and self.noise_enabled):
            return x_init

        # Sample noise from gaussian
        noise = torch.normal(0, self.noise_std, size=x_init.shape,
                           device=x_init.device, dtype=x_init.dtype)

        return x_init + noise

    def forward(self, x, _=None):
        # Forward pass with noise augmentation
        x, x_init = list(zip(*x))

        # Apply noise to initialization during training
        x_init_noisy = torch.stack([self.apply_calibration_noise(init) for init in x_init])

        # Compute initial hidden states from noisy calibration
        nd = self.rnn.num_layers * (2 if self.rnn.bidirectional else 1)
        nh = self.rnn.hidden_size
        h, c = self.init_net(x_init_noisy).view(-1, 2, nd, nh).permute(1, 2, 0, 3)

        # Forward through RNN with computed initial states
        return super(RobustRNNWithInit, self).forward(x, (h, c))


class RobustPIP(nn.Module):
    #Full PIP model with robust RNNWithInit layers

    def __init__(self, original_pip_model, noise_std=0.1):
        # Initialize the robust PIP
        super().__init__()

        # Copy all attributes from original model
        self.__dict__.update(original_pip_model.__dict__)

        # Replace RNNWithInit layers with robust versions
        self.rnn1 = self._create_robust_rnn(original_pip_model.rnn1, noise_std)
        self.rnn4 = self._create_robust_rnn(original_pip_model.rnn4, noise_std)

        # Keep other RNNs as-is
        self.rnn2 = original_pip_model.rnn2
        self.rnn3 = original_pip_model.rnn3
        self.rnn5 = original_pip_model.rnn5

        # Copy other components
        self.inverse_kinematics_R = original_pip_model.inverse_kinematics_R
        self.forward_kinematics = original_pip_model.forward_kinematics
        self.dynamics_optimizer = original_pip_model.dynamics_optimizer
        self.rnn_states = original_pip_model.rnn_states

    def _create_robust_rnn(self, original_rnn, noise_std):
        #Crete the robust RNN
        robust_rnn = RobustRNNWithInit(
            input_size=original_rnn.linear1.in_features,
            output_size=original_rnn.linear2.out_features,
            hidden_size=original_rnn.rnn.hidden_size,
            num_rnn_layer=original_rnn.rnn.num_layers,
            dropout=0.4,  # Match original
            noise_std=noise_std,
            noise_enabled=True
        )

        # Copy weights from original
        robust_rnn.load_state_dict(original_rnn.state_dict())
        return robust_rnn

    def set_training_mode(self, training=True, noise_std=None):
        # Set up training
        self.train(training)
        if hasattr(self.rnn1, 'set_noise_params'):
            self.rnn1.set_noise_params(noise_std=noise_std, noise_enabled=training)
        if hasattr(self.rnn4, 'set_noise_params'):
            self.rnn4.set_noise_params(noise_std=noise_std, noise_enabled=training)

    def forward(self, x):
        # Forward pass copied from original PIP
        x, lj_init, jvel_init = list(zip(*x))
        leaf_joint = self.rnn1(list(zip(x, lj_init)))
        full_joint = self.rnn2([torch.cat(_, dim=-1) for _ in zip(leaf_joint, x)])
        global_6d_pose = self.rnn3([torch.cat(_, dim=-1) for _ in zip(full_joint, x)])
        joint_velocity = self.rnn4(list(zip([torch.cat(_, dim=-1) for _ in zip(full_joint, x)], jvel_init)))
        contact = self.rnn5([torch.cat(_, dim=-1) for _ in zip(full_joint, x)])
        return leaf_joint, full_joint, global_6d_pose, joint_velocity, contact


def create_robust_pip_model(noise_std=0.1):
    # Function to create and initialize the robust PIP model

    # Load original PIP model
    original_model = PIP()

    # Create robust version
    robust_model = RobustPIP(original_model, noise_std=noise_std)

    return robust_model