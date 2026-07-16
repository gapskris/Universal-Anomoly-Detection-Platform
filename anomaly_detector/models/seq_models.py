import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from .base import BaseAnomalyDetector

class PyTorchAutoencoder(nn.Module):
    """
    Sleek Feedforward Autoencoder PyTorch model.
    """
    def __init__(self, input_dim: int, bottleneck_dim: int = 8):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, bottleneck_dim),
            nn.ReLU()
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


class AutoencoderDetector(BaseAnomalyDetector):
    """
    Unsupervised Reconstruction-based Autoencoder anomaly detector.
    Supports GPU acceleration if CUDA is available.
    """
    def __init__(self, contamination: float = 0.05, bottleneck_dim: int = 8, 
                 epochs: int = 30, batch_size: int = 32, lr: float = 0.001,
                 random_state: int = 42):
        self.contamination = contamination
        self.bottleneck_dim = bottleneck_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        
        # Set seed
        torch.manual_seed(random_state)
        
        # Select device (GPU/CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.threshold = None

    def fit(self, X: np.ndarray):
        # X shape: (n_windows, window_size, n_features)
        n_windows, window_size, n_features = X.shape
        input_dim = window_size * n_features
        
        # Flatten windows for Dense Autoencoder
        X_flat = X.reshape(n_windows, -1)
        
        # Convert to torch tensor
        X_tensor = torch.tensor(X_flat, dtype=torch.float32)
        dataset = TensorDataset(X_tensor, X_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # Build model and move to device
        self.model = PyTorchAutoencoder(input_dim, self.bottleneck_dim).to(self.device)
        self.model.train()
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        
        print(f"Training Autoencoder on {self.device}...")
        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch_x, _ in dataloader:
                batch_x = batch_x.to(self.device)
                
                optimizer.zero_grad()
                output = self.model(batch_x)
                loss = criterion(output, batch_x)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item() * batch_x.size(0)
            
            # Print epoch status occasionally
            if (epoch + 1) % 10 == 0 or epoch == 0:
                avg_loss = total_loss / n_windows
                print(f"  Epoch {epoch+1:02d}/{self.epochs:02d} | Avg Loss: {avg_loss:.5f}")
                
        # Set evaluation threshold on training data
        self.model.eval()
        with torch.no_grad():
            X_all = X_tensor.to(self.device)
            preds = self.model(X_all)
            # Row-wise MSE reconstruction error
            reconstruction_errors = torch.mean((preds - X_all) ** 2, dim=1).cpu().numpy()
            
        # The threshold is the percentile matching contamination
        self.threshold = np.percentile(reconstruction_errors, (1 - self.contamination) * 100)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None or self.threshold is None:
            raise ValueError("Model is not fitted yet.")
            
        n_windows, window_size, n_features = X.shape
        X_flat = X.reshape(n_windows, -1)
        X_tensor = torch.tensor(X_flat, dtype=torch.float32).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_tensor)
            reconstruction_errors = torch.mean((preds - X_tensor) ** 2, dim=1).cpu().numpy()
            
        is_anomaly = reconstruction_errors > self.threshold
        return is_anomaly, reconstruction_errors
