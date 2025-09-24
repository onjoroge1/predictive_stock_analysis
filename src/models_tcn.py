import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import os
import logging
from typing import Tuple, Dict, List, Optional
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)

class TemporalBlock(nn.Module):
    """Temporal Convolutional Block with dilated convolutions."""
    
    def __init__(self, n_inputs: int, n_outputs: int, kernel_size: int, 
                 stride: int, dilation: int, padding: int, dropout: float = 0.1):
        super(TemporalBlock, self).__init__()
        
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                              stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                              stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        
        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                self.conv2, self.chomp2, self.relu2, self.dropout2)
        
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        
    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class Chomp1d(nn.Module):
    """Remove padding from the end of the sequence."""
    
    def __init__(self, chomp_size: int):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size
        
    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TCNRegressor(nn.Module):
    """Temporal Convolutional Network for regression."""
    
    def __init__(self, num_inputs: int, num_channels: List[int], 
                 kernel_size: int = 5, dropout: float = 0.1, 
                 output_size: int = 1):
        super(TCNRegressor, self).__init__()
        
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            layers += [TemporalBlock(in_channels, out_channels, kernel_size,
                                   stride=1, dilation=dilation_size,
                                   padding=(kernel_size-1) * dilation_size,
                                   dropout=dropout)]
        
        self.network = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], output_size)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, features)
        # TCN expects: (batch_size, features, seq_len)
        x = x.transpose(1, 2)
        
        # Pass through TCN
        y = self.network(x)
        
        # Take the last time step
        y = y[:, :, -1]
        
        # Linear output layer
        output = self.linear(y)
        
        return output

class TCNModel:
    """Wrapper class for TCN models."""
    
    def __init__(self, config: dict):
        self.config = config
        self.models = {}  # Store models for each horizon
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
    def prepare_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prepare data for PyTorch training."""
        
        # Handle NaN values
        if np.isnan(X).any():
            logger.warning("NaN values found in X, replacing with 0")
            X = np.nan_to_num(X, nan=0.0)
            
        if np.isnan(y).any():
            logger.warning("NaN values found in y, removing samples")
            valid_idx = ~np.isnan(y)
            X = X[valid_idx]
            y = y[valid_idx]
        
        # Clip extreme values
        X = np.clip(X, -5, 5)  # Clip to ±5 standard deviations
        y = np.clip(y, -1, 1)  # Clip returns to ±100%
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.FloatTensor(y).to(self.device)
        
        return X_tensor, y_tensor
    
    def create_model(self, input_size: int, horizon: str) -> TCNRegressor:
        """Create TCN model for specific horizon."""
        
        model = TCNRegressor(
            num_inputs=input_size,
            num_channels=self.config.get('channels', [32, 64, 64]),
            kernel_size=self.config.get('kernel_size', 5),
            dropout=self.config.get('dropout', 0.1),
            output_size=1
        ).to(self.device)
        
        return model
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray,
                   X_valid: np.ndarray, y_valid: np.ndarray,
                   horizon: str, epochs: int = 100, batch_size: int = 32,
                   learning_rate: float = 0.001) -> TCNRegressor:
        """Train TCN model for specific horizon."""
        
        # Prepare data
        X_train_tensor, y_train_tensor = self.prepare_data(X_train, y_train)
        X_valid_tensor, y_valid_tensor = self.prepare_data(X_valid, y_valid)
        
        # Create model
        input_size = X_train_tensor.shape[2]  # Number of features
        model = self.create_model(input_size, horizon)
        
        # Loss and optimizer
        criterion = nn.HuberLoss()  # Robust to outliers
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        
        # Data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 20
        best_model_state = model.state_dict().copy()  # Initialize best model state
        
        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                train_loss += loss.item()
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_valid_tensor).squeeze()
                val_loss = criterion(val_outputs, y_valid_tensor).item()
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model state
                best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
            
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}: Train Loss: {train_loss/len(train_loader):.6f}, "
                          f"Val Loss: {val_loss:.6f}")
        
        # Load best model state
        model.load_state_dict(best_model_state)
        self.models[horizon] = model
        
        # Calculate final metrics
        model.eval()
        with torch.no_grad():
            train_pred = model(X_train_tensor).squeeze().cpu().numpy()
            val_pred = model(X_valid_tensor).squeeze().cpu().numpy()
            
            train_mae = mean_absolute_error(y_train, train_pred)
            val_mae = mean_absolute_error(y_valid, val_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
            val_rmse = np.sqrt(mean_squared_error(y_valid, val_pred))
        
        logger.info(f"TCN {horizon} - Train MAE: {train_mae:.6f}, Val MAE: {val_mae:.6f}")
        logger.info(f"TCN {horizon} - Train RMSE: {train_rmse:.6f}, Val RMSE: {val_rmse:.6f}")
        
        return model
    
    def predict(self, X: np.ndarray, horizon: str) -> np.ndarray:
        """Make predictions with trained model."""
        
        if horizon not in self.models:
            logger.error(f"Model for horizon {horizon} not found")
            return np.array([])
        
        # Prepare data
        X_tensor, _ = self.prepare_data(X, np.zeros(X.shape[0]))  # Dummy y for preprocessing
        
        # Predict
        model = self.models[horizon]
        model.eval()
        
        with torch.no_grad():
            predictions = model(X_tensor).squeeze().cpu().numpy()
        
        return predictions
    
    def save_model(self, horizon: str, filepath: str):
        """Save model for specific horizon."""
        
        if horizon not in self.models:
            logger.error(f"Model for horizon {horizon} not found")
            return
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model state dict
        torch.save({
            'model_state_dict': self.models[horizon].state_dict(),
            'config': self.config,
            'horizon': horizon
        }, filepath)
        
        logger.info(f"Saved TCN model for horizon {horizon} to {filepath}")
    
    def load_model(self, horizon: str, filepath: str, input_size: int):
        """Load model for specific horizon."""
        
        try:
            checkpoint = torch.load(filepath, map_location=self.device)
            
            # Create model with same architecture
            model = self.create_model(input_size, horizon)
            model.load_state_dict(checkpoint['model_state_dict'])
            
            self.models[horizon] = model
            
            logger.info(f"Loaded TCN model for horizon {horizon} from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading model for horizon {horizon}: {e}")

def train_tcn_models(X_train: np.ndarray, y_train_dict: Dict[str, np.ndarray],
                    X_valid: np.ndarray, y_valid_dict: Dict[str, np.ndarray],
                    config: dict, save_dir: str = "models/checkpoints") -> TCNModel:
    """Train TCN models for all horizons."""
    
    model = TCNModel(config)
    
    # Train models for each horizon
    for horizon in y_train_dict.keys():
        if horizon.startswith('y_reg_h'):
            horizon_name = horizon.replace('y_reg_h', 'h')
            
            logger.info(f"Training TCN model for horizon {horizon_name}")
            
            # Train model
            model.train_model(
                X_train, y_train_dict[horizon],
                X_valid, y_valid_dict[horizon],
                horizon_name,
                epochs=config.get('epochs', 100),
                batch_size=config.get('batch_size', 32),
                learning_rate=config.get('learning_rate', 0.001)
            )
            
            # Save model
            model_path = os.path.join(save_dir, f"tcn_{horizon_name}.pt")
            model.save_model(horizon_name, model_path)
    
    return model
