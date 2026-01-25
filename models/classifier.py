import torch
import torch.nn as nn


class RealFakeClassifier(nn.Module):
    """Classifier for real/fake prediction using residual features"""
    
    def __init__(self, dim_s=256, dim_y=2, K=None, use_gamma=False):
        super().__init__()
        input_dim = dim_s + (K if use_gamma and K is not None else 0)

        # Three-layer MLP with dropout
        self.fc1 = nn.Linear(input_dim, 128)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(64, dim_y)

    def forward(self, x, return_features=False):
        """
        Args:
            x: [B, input_dim]
            return_features: whether to return second-to-last layer features
        Returns:
            logits: [B, 2]
            features (optional): [B, 64] second-to-last layer features
        """
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.relu2(x)
        features = self.dropout2(x)
        
        logits = self.fc3(features)
        
        if return_features:
            return logits, features
        return logits