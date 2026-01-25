import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict, deque


class ContentPrototypeDecoupler(nn.Module):
    """
    Fair GMM Decoupler for content-agnostic representation learning
    Uses Gaussian Mixture Models with fairness-aware prototype balancing
    """

    def __init__(
        self,
        dim_s=128,
        K=3,
        num_groups=10,
        memory_size=10,
        min_covar=1e-2,
        em_max_iter=15,
        em_tol=1e-4,
    ):
        super().__init__()
        self.dim_s = dim_s
        self.K = K
        self.num_groups = num_groups
        self.min_covar = min_covar
        self.em_max_iter = em_max_iter
        self.em_tol = em_tol
        self.memory_size = memory_size

        self.memory = defaultdict(lambda: deque(maxlen=memory_size))
        self.seen_groups = set()

        print(f"  Memory size: {memory_size}")
        print(f"  K clusters: {K}")
        print(f"  Fair mechanism: Fixed strength (Algorithm 1 Line 18)")
        
    def _kmeans_plusplus_init(self, x, K):
        """K-means++ initialization for GMM centers"""
        N, D = x.shape
        device = x.device
        
        # Pick first center randomly
        centers = [x[torch.randint(0, N, (1,), device=device).item()]]
        
        # Pick subsequent centers based on distance
        for _ in range(1, K):
            dists = torch.stack([
                torch.sum((x - c) ** 2, dim=1) for c in centers
            ], dim=1).min(dim=1)[0]
            
            # Safety check for numerical stability
            if dists.sum() < 1e-9:
                idx = torch.randint(0, N, (1,), device=device).item()
            else:
                probs = dists / dists.sum()
                probs = torch.clamp(probs, min=0.0)
                
                if probs.sum() < 1e-9:
                    idx = torch.randint(0, N, (1,), device=device).item()
                else:
                    probs = probs / probs.sum()
                    idx = torch.multinomial(probs, 1).item()
            
            centers.append(x[idx])
        
        return torch.stack(centers)
        
    def _init_gmm_params(self, x, K):
        """Initialize GMM parameters"""
        N = x.shape[0]
        device = x.device

        if N >= K:
            mu = self._kmeans_plusplus_init(x, K)
        else:
            mu = x.mean(dim=0, keepdim=True).repeat(K, 1)
            mu = mu + torch.randn_like(mu) * 0.1

        sigma = torch.ones(K, self.dim_s, device=device) * 0.5
        pi = torch.ones(K, device=device) / K
        
        return mu, sigma, pi

    def _e_step(self, x, mu, sigma, pi):
        """E-step: compute responsibilities"""
        N, D = x.shape
        K = mu.shape[0]
        device = x.device
        
        sigma = torch.clamp(sigma, min=self.min_covar)

        x_exp = x.unsqueeze(1)
        mu_exp = mu.unsqueeze(0)
        sigma_exp = sigma.unsqueeze(0)

        log_gauss = -0.5 * ((x_exp - mu_exp) ** 2 / sigma_exp).sum(dim=2)
        log_gauss = log_gauss - 0.5 * torch.log(sigma_exp).sum(dim=2)
        log_gauss = log_gauss - 0.5 * D * torch.log(torch.tensor(2 * 3.14159, device=device))
        
        log_pi = torch.log(torch.clamp(pi, min=1e-9)).unsqueeze(0)
        joint = log_gauss + log_pi
        log_px = torch.logsumexp(joint, dim=1, keepdim=True)
        gamma = torch.exp(joint - log_px)
        gamma = gamma / (gamma.sum(dim=1, keepdim=True) + 1e-9)
        avg_ll = log_px.mean()
        
        return gamma, avg_ll

    def _m_step_standard(self, x, gamma):
        """M-step: update GMM parameters"""
        N, D = x.shape
        K = gamma.shape[1]
        
        N_k = gamma.sum(dim=0) + 1e-9
        mu = (gamma.t() @ x) / N_k.unsqueeze(1)
        
        diff = x.unsqueeze(1) - mu.unsqueeze(0)
        sigma = (gamma.unsqueeze(2) * diff ** 2).sum(dim=0) / N_k.unsqueeze(1)
        sigma = torch.clamp(sigma, min=self.min_covar)
        
        pi = N_k / N_k.sum()
        
        return mu, sigma, pi, N_k

    def _run_em_with_fair_multigroup(self, group_data_dict, lambda_fair, max_iter=None):
        """Run EM with fairness constraints across multiple groups"""
        if max_iter is None:
            max_iter = self.em_max_iter
        
        K = self.K
        groups = list(group_data_dict.keys())
        G = len(groups)
        
        # Initialize GMM params for each group
        for g, data in group_data_dict.items():
            data['mu'], data['sigma'], data['pi'] = self._init_gmm_params(data['x'], K)
        
        prev_total_ll = -1e9
        
        # EM iterations
        for iter_idx in range(max_iter):
            total_ll = 0.0
            
            # E-step for all groups
            for g, data in group_data_dict.items():
                gamma, ll = self._e_step(data['x'], data['mu'], data['sigma'], data['pi'])
                data['gamma'] = gamma
                data['ll'] = ll
                data['gamma_mean'] = gamma.mean(dim=0)
                total_ll += ll.item()
            
            if abs(total_ll - prev_total_ll) < self.em_tol * G:
                break
            prev_total_ll = total_ll
            
            # M-step for all groups
            for g, data in group_data_dict.items():
                data['mu'], data['sigma'], _, data['N_k'] = self._m_step_standard(
                    data['x'], data['gamma']
                )
            
            # Apply fairness constraint if multiple groups
            if G > 1 and lambda_fair > 0:
                gamma_means = torch.stack([
                    data['gamma_mean'] for data in group_data_dict.values()
                ])
                target = gamma_means.mean(dim=0)
                
                for g, data in group_data_dict.items():
                    N_g = data['x'].shape[0]
                    N_k_g = data['N_k']
                    gamma_mean_g = data['gamma_mean']
                    
                    denominators = torch.zeros_like(N_k_g)
                    
                    for k in range(K):
                        diff_k = gamma_mean_g[k] - target[k]
                        
                        if diff_k > 0:
                            denominators[k] = N_g + lambda_fair
                        else:
                            denominators[k] = N_g - lambda_fair
                    
                    denominators = torch.clamp(denominators, min=N_g * 0.1)
                    
                    pi_g = N_k_g / denominators
                    pi_g = torch.clamp(pi_g, min=1e-9)
                    pi_g = pi_g / pi_g.sum()
                    
                    data['pi'] = pi_g
            else:
                for g, data in group_data_dict.items():
                    data['pi'] = data['N_k'] / data['N_k'].sum()
        
        # Final E-step
        for g, data in group_data_dict.items():
            gamma_final, ll_final = self._e_step(
                data['x'], data['mu'], data['sigma'], data['pi']
            )
            data['gamma'] = gamma_final
            data['ll'] = ll_final / data['x'].shape[1]
            data['gamma_mean'] = gamma_final.mean(dim=0)
        
        return group_data_dict

    def forward(self, s, content_labels, lambda_fair: float = 0.1):
        """
        Forward pass with GMM alignment
        
        Args:
            s: semantic features [B, dim_s]
            content_labels: content category labels [B]
            lambda_fair: fairness regularization strength
            
        Returns:
            s_tilde: aligned features
            gamma: cluster assignments
            loss_dict: dictionary of losses
        """
        B, D = s.shape
        device = s.device

        s = s.detach()

        if not self.training:
            return self._eval_forward(s, content_labels, lambda_fair)

        s_tilde = torch.zeros_like(s)
        gamma_full = torch.zeros(B, self.K, device=device)

        # Update memory with current batch
        for i in range(B):
            g = int(content_labels[i].item())
            self.memory[g].append(s[i].detach())
            self.seen_groups.add(g)

        groups_to_process = content_labels.unique().tolist()
        
        group_data_dict = {}
        
        # Prepare data for each group
        for g_int in groups_to_process:
            mask = (content_labels == g_int)
            x_batch = s[mask]
            n_batch = x_batch.shape[0]
            
            # Merge with memory
            mem_list = list(self.memory[g_int])
            if len(mem_list) > 0:
                mem_tensor = torch.stack(mem_list).to(device).detach()
                x_g = torch.cat([x_batch, mem_tensor], dim=0)
            else:
                x_g = x_batch
            
            N_g = x_g.shape[0]
            
            if N_g < self.K:
                continue
            
            group_data_dict[g_int] = {
                'x': x_g,
                'n_batch': n_batch,
            }
        
        if len(group_data_dict) == 0:
            return s_tilde, gamma_full, {
                "gmm_consistency": torch.tensor(0.0, device=device),
                "gmm_recon": torch.tensor(0.0, device=device),
                "gmm_nll": torch.tensor(0.0, device=device),
                "total": torch.tensor(0.0, device=device),
            }
        
        # Run EM with fairness
        group_results = self._run_em_with_fair_multigroup(
            group_data_dict, 
            lambda_fair=lambda_fair,
            max_iter=self.em_max_iter
        )
        
        # Project onto prototypes
        for g_int, results in group_results.items():
            mask = (content_labels == g_int)
            n_batch = results['n_batch']
            
            gamma_batch = results['gamma'][:n_batch]
            
            s_tilde[mask] = gamma_batch @ results['mu']
            gamma_full[mask] = gamma_batch
        
        # Compute fairness loss
        if len(group_results) > 1:
            gamma_means = torch.stack([
                results['gamma_mean'] for results in group_results.values()
            ], dim=0)
            
            fair_loss = torch.abs(
                gamma_means - gamma_means.mean(dim=0, keepdim=True)
            ).mean()
        else:
            fair_loss = torch.tensor(0.0, device=device)
        
        # Reconstruction loss
        rec_losses = []
        for g_int in groups_to_process:
            if g_int not in group_results:
                continue
            mask = (content_labels == g_int)
            if mask.any():
                rec_loss_g = F.l1_loss(s_tilde[mask], s[mask])
                rec_losses.append(rec_loss_g)
        
        rec_loss = torch.stack(rec_losses).mean() if len(rec_losses) > 0 \
                   else torch.tensor(0.0, device=device)
        
        # Negative log-likelihood
        nll_values = [results['ll'] for results in group_results.values()]
        weighted_nll = -torch.stack(nll_values).mean() if len(nll_values) > 0 \
                       else torch.tensor(0.0, device=device)
        weighted_nll = weighted_nll.detach()
        
        return s_tilde, gamma_full, {
            "gmm_consistency": fair_loss.detach(),
            "gmm_recon": rec_loss,
            "gmm_nll": weighted_nll,
            "total": rec_loss,
        }

    def _eval_forward(self, s, content_labels, lambda_fair):
        """Evaluation mode forward pass"""
        B, D = s.shape
        device = s.device
        
        s_tilde = torch.zeros_like(s)
        gamma_full = torch.zeros(B, self.K, device=device)
        
        unique_labels = content_labels.unique()
        
        for label in unique_labels:
            mask = (content_labels == label)
            s_group = s[mask]
            g_int = int(label.item())
            
            if g_int in self.memory and len(self.memory[g_int]) >= self.K:
                mem_samples = torch.stack(list(self.memory[g_int])).to(device)
                
                mu, sigma, pi = self._init_gmm_params(mem_samples, self.K)
                gamma_group, _ = self._e_step(s_group, mu, sigma, pi)
                
                s_tilde[mask] = gamma_group @ mu
                gamma_full[mask] = gamma_group
            else:
                s_tilde[mask] = s_group
                gamma_full[mask] = 1.0 / self.K
        
        loss_dict = {
            "gmm_consistency": torch.tensor(0.0, device=device),
            "gmm_recon": torch.tensor(0.0, device=device),
            "gmm_nll": torch.tensor(0.0, device=device),
            "total": torch.tensor(0.0, device=device),
        }
        
        return s_tilde.detach(), gamma_full.detach(), loss_dict