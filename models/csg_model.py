import torch
import torch.nn as nn
import sys
sys.path.append('..')
from torch.distributions import Normal
from easydict import EasyDict as edic

class CSGEncoder(nn.Module):
    """Encoder: x -> (s, v) following CSG architecture"""
    def __init__(self, dim_x=512, dim_s=256, dim_v=128, 
                 std_v1x_val=-1., std_s1vx_val=-1.):
        super().__init__()
        
        if dim_x is None:
            raise ValueError("Please specify dim_x")
        
        self.dim_x = dim_x
        self.dim_s = dim_s
        self.dim_v = dim_v
        self.shape_s = (dim_s,)
        self.shape_v = (dim_v,)
        
        # Encoder network
        self.f_x2prev = nn.Sequential(
            nn.Linear(dim_x, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU()
        )
        
        # v branch
        self.f_prev2v_mean = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, dim_v)
        )
        
        # parav for s
        self.f_prev2parav = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU()
        )
        
        # s branch (conditioned on v and parav)
        self.f_vparav2s_mean = nn.Sequential(
            nn.Linear(dim_v + 256, 256),
            nn.ReLU(),
            nn.Linear(256, dim_s)
        )
        
        # std networks (learnable if val <= 0)
        self.learn_std_v = std_v1x_val <= 0
        self.learn_std_s = std_s1vx_val <= 0
        
        if self.learn_std_v:
            self.f_prev2v_std = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, dim_v),
                nn.Softplus()
            )
        else:
            self.std_v_val = std_v1x_val
            
        if self.learn_std_s:
            self.f_vparav2s_std = nn.Sequential(
                nn.Linear(dim_v + 256, 256),
                nn.ReLU(),
                nn.Linear(256, dim_s),
                nn.Softplus()
            )
        else:
            self.std_s_val = std_s1vx_val
    
    def v1x(self, x):
        prev = self.f_x2prev(x)
        v_mean = self.f_prev2v_mean(prev)
        return v_mean
    
    def std_v1x(self, x):
        if self.learn_std_v:
            prev = self.f_x2prev(x)
            return self.f_prev2v_std(prev)
        else:
            return torch.full((x.shape[0], self.dim_v), 
                            self.std_v_val, device=x.device)
    
    def s1vx(self, v, x):
        prev = self.f_x2prev(x)
        parav = self.f_prev2parav(prev)
        vparav = torch.cat([v, parav], dim=-1)
        s_mean = self.f_vparav2s_mean(vparav)
        return s_mean
    
    def std_s1vx(self, v, x):
        if self.learn_std_s:
            prev = self.f_x2prev(x)
            parav = self.f_prev2parav(prev)
            vparav = torch.cat([v, parav], dim=-1)
            return self.f_vparav2s_std(vparav)
        else:
            return torch.full((x.shape[0], self.dim_s), 
                            self.std_s_val, device=x.device)
    
    def forward(self, x):
        """
        Args:
            x: [B, dim_x] CLIP embeddings
        Returns:
            s_mean, s_std, v_mean, v_std
        """
        v_mean = self.v1x(x)
        v_std = self.std_v1x(x)
        s_mean = self.s1vx(v_mean, x)
        s_std = self.std_s1vx(v_mean, x)
        
        return s_mean, s_std, v_mean, v_std



class CSGDecoder(nn.Module):
    """Decoder: (s, v) -> image reconstruction"""
    def __init__(self, dim_s=256, dim_v=128, dim_x=224):
        super().__init__()
        self.img_size = dim_x
        
        # FC layer: map latent to feature map
        self.fc = nn.Sequential(
            nn.Linear(dim_s + dim_v, 128 * 7 * 7),
            nn.ReLU()
        )
        
        # Transposed convolutions: 7x7 -> 224x224
        self.decoder = nn.Sequential(
            # 7x7 -> 14x14
            nn.ConvTranspose2d(128, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            # 14x14 -> 28x28
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            # 28x28 -> 56x56
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            # 56x56 -> 112x112
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            
            # 112x112 -> 224x224
            nn.ConvTranspose2d(16, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh()  # Output range [-1, 1] to match normalize
        )
    
    def forward(self, s, v):
        """
        Args:
            s: [B, dim_s]
            v: [B, dim_v]
        Returns:
            img_recon: [B, 3, 224, 224] reconstructed image
        """
        sv = torch.cat([s, v], dim=-1)  # [B, dim_s + dim_v]
        x = self.fc(sv)                  # [B, 128*7*7]
        x = x.view(-1, 128, 7, 7)        # [B, 128, 7, 7]
        x = self.decoder(x)              # [B, 3, 224, 224]
        return x