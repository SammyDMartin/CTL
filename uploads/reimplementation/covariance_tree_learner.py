"""
Covariance Tree Learner (CTL) - Modern Implementation
A novel transfer learning method for time series that learns abstract kernel structures
independently of their parameters.

Based on the 2019 MSc thesis "Compositional Transfer Learning in Time Series"
Reimplemented with modern Python libraries (2025)
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF, WhiteKernel, ConstantKernel, 
    Matern, RationalQuadratic, ExpSineSquared,
    Sum, Product
)
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import copy


class KernelStructure:
    """Represents a kernel's compositional structure as a tree"""
    
    def __init__(self, kernel_type: str, children: Optional[List['KernelStructure']] = None):
        self.kernel_type = kernel_type  # e.g., 'RBF', 'Sum', 'Product', 'Periodic'
        self.children = children or []
    
    def __repr__(self):
        if not self.children:
            return self.kernel_type
        if len(self.children) == 1:
            return f"{self.kernel_type}({self.children[0]})"
        return f"{self.kernel_type}({', '.join(str(c) for c in self.children)})"
    
    def __eq__(self, other):
        if not isinstance(other, KernelStructure):
            return False
        return (self.kernel_type == other.kernel_type and 
                self.children == other.children)
    
    def __hash__(self):
        return hash((self.kernel_type, tuple(self.children)))


class PCFGPrior:
    """
    Probabilistic Context-Free Grammar for kernel structures.
    Learns production rule probabilities from a corpus of successful kernels.
    """
    
    def __init__(self):
        self.production_counts = defaultdict(int)  # Maps (parent, production) -> count
        self.total_counts = defaultdict(int)        # Maps parent -> total count
        
    def add_structure(self, structure: KernelStructure, weight: float = 1.0):
        """Add a kernel structure to the grammar, accumulating production rule counts"""
        self._traverse_and_count(structure, weight)
    
    def _traverse_and_count(self, structure: KernelStructure, weight: float):
        """Recursively traverse structure and count production rules"""
        if not structure.children:
            # Base kernel - count as production from Start
            self.production_counts[('Start', structure.kernel_type)] += weight
            self.total_counts['Start'] += weight
        else:
            # Compositional kernel
            parent = structure.kernel_type
            for child in structure.children:
                child_type = child.kernel_type
                self.production_counts[(parent, child_type)] += weight
                self.total_counts[parent] += weight
                # Recurse
                self._traverse_and_count(child, weight)
    
    def get_probability(self, parent: str, production: str) -> float:
        """Get the probability of a production rule given the parent"""
        if self.total_counts[parent] == 0:
            return 1e-10  # Small probability for unseen rules
        return self.production_counts[(parent, production)] / self.total_counts[parent]
    
    def log_probability(self, structure: KernelStructure) -> float:
        """Calculate the log probability of a kernel structure under this grammar"""
        return self._recursive_log_prob(structure)
    
    def _recursive_log_prob(self, structure: KernelStructure) -> float:
        """Recursively calculate log probability of structure"""
        if not structure.children:
            # Base kernel
            prob = self.get_probability('Start', structure.kernel_type)
            return np.log(prob + 1e-10)
        
        # Compositional kernel
        log_prob = 0.0
        parent = structure.kernel_type
        for child in structure.children:
            prob = self.get_probability(parent, child.kernel_type)
            log_prob += np.log(prob + 1e-10)
            # Recurse
            log_prob += self._recursive_log_prob(child)
        return log_prob
    
    def summary(self) -> str:
        """Return a human-readable summary of learned production rules"""
        lines = ["PCFG Production Rules:"]
        for parent in sorted(self.total_counts.keys()):
            lines.append(f"\n{parent} →")
            for (p, prod), count in sorted(self.production_counts.items()):
                if p == parent:
                    prob = count / self.total_counts[parent]
                    lines.append(f"  {prod}: {prob:.3f} (count: {count})")
        return '\n'.join(lines)


def parse_sklearn_kernel(kernel) -> KernelStructure:
    """Parse an sklearn kernel object into a KernelStructure tree"""
    kernel_class = kernel.__class__.__name__
    
    # Base kernels
    if kernel_class == 'RBF':
        return KernelStructure('RBF')
    elif kernel_class == 'Matern':
        return KernelStructure('Matern')
    elif kernel_class == 'ExpSineSquared':
        return KernelStructure('Periodic')
    elif kernel_class == 'RationalQuadratic':
        return KernelStructure('RationalQuadratic')
    elif kernel_class == 'WhiteKernel':
        return KernelStructure('White')
    elif kernel_class == 'ConstantKernel':
        return KernelStructure('Constant')
    
    # Compositional kernels
    elif kernel_class == 'Sum':
        k1 = kernel.get_params()['k1']
        k2 = kernel.get_params()['k2']
        children = [parse_sklearn_kernel(k1), parse_sklearn_kernel(k2)]
        return KernelStructure('Sum', children)
    elif kernel_class == 'Product':
        k1 = kernel.get_params()['k1']
        k2 = kernel.get_params()['k2']
        children = [parse_sklearn_kernel(k1), parse_sklearn_kernel(k2)]
        return KernelStructure('Product', children)
    else:
        return KernelStructure('Unknown')


def structure_to_sklearn_kernel(structure: KernelStructure):
    """Convert a KernelStructure to an sklearn kernel object with default parameters"""
    if structure.kernel_type == 'RBF':
        return RBF(length_scale=1.0)
    elif structure.kernel_type == 'Matern':
        return Matern(length_scale=1.0, nu=1.5)
    elif structure.kernel_type == 'Periodic':
        return ExpSineSquared(length_scale=1.0, periodicity=1.0)
    elif structure.kernel_type == 'RationalQuadratic':
        return RationalQuadratic(length_scale=1.0, alpha=1.0)
    elif structure.kernel_type == 'White':
        return WhiteKernel(noise_level=1e-5)
    elif structure.kernel_type == 'Constant':
        return ConstantKernel(constant_value=1.0)
    elif structure.kernel_type == 'Sum':
        k1 = structure_to_sklearn_kernel(structure.children[0])
        k2 = structure_to_sklearn_kernel(structure.children[1])
        return k1 + k2
    elif structure.kernel_type == 'Product':
        k1 = structure_to_sklearn_kernel(structure.children[0])
        k2 = structure_to_sklearn_kernel(structure.children[1])
        return k1 * k2
    else:
        return RBF(length_scale=1.0)  # Default fallback


def fit_gp_and_get_mll(X: np.ndarray, y: np.ndarray, kernel) -> Tuple[GaussianProcessRegressor, float]:
    """
    Fit a GP with the given kernel and return the fitted model and marginal log-likelihood.
    Uses sklearn's built-in optimization.
    """
    gp = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,  # Multiple random starts for better optimization
        normalize_y=True,
        alpha=1e-6  # Noise regularization
    )
    
    gp.fit(X, y)
    
    # Get the log marginal likelihood
    mll = gp.log_marginal_likelihood(gp.kernel_.theta)
    
    return gp, mll


class CovarianceTreeLearner:
    """
    The Covariance Tree Learner - transfers abstract kernel structures between related time series.
    
    Key innovation: Learns which structural patterns (RBF, Periodic, etc.) appear frequently
    across a corpus, then uses this as an informed prior when fitting new time series.
    """
    
    def __init__(self, max_depth: int = 4):
        self.pcfg_prior = PCFGPrior()
        self.max_depth = max_depth
        self.corpus_structures = []
        
    def learn_from_corpus(self, corpus: List[Tuple[np.ndarray, np.ndarray]], 
                          candidate_kernels: Optional[List] = None):
        """
        Learn structural patterns from a corpus of time series.
        
        Args:
            corpus: List of (X, y) pairs representing related time series
            candidate_kernels: List of kernel structures to try on each series
        """
        if candidate_kernels is None:
            candidate_kernels = self._default_candidate_kernels()
        
        print(f"Learning from corpus of {len(corpus)} time series...")
        
        for i, (X, y) in enumerate(corpus):
            print(f"\n  Processing time series {i+1}/{len(corpus)}...")
            best_kernel = None
            best_mll = -np.inf
            
            # Try each candidate kernel
            for kernel in candidate_kernels:
                try:
                    gp, mll = fit_gp_and_get_mll(X, y, kernel)
                    print(f"    {kernel}: MLL = {mll:.2f}")
                    
                    if mll > best_mll:
                        best_mll = mll
                        best_kernel = gp.kernel_
                except Exception as e:
                    print(f"    {kernel}: Failed ({str(e)[:50]})")
                    continue
            
            if best_kernel is not None:
                # Parse the best kernel structure
                structure = parse_sklearn_kernel(best_kernel)
                self.corpus_structures.append(structure)
                
                # Add to PCFG with weight proportional to fit quality
                weight = np.exp(best_mll / 100)  # Normalize to reasonable scale
                self.pcfg_prior.add_structure(structure, weight)
                
                print(f"  → Best: {structure} (MLL: {best_mll:.2f})")
        
        print(f"\n{self.pcfg_prior.summary()}")
    
    def _default_candidate_kernels(self) -> List:
        """Default set of candidate kernel structures to try"""
        return [
            # Base kernels
            RBF(),
            ExpSineSquared(periodicity=1.0),
            Matern(nu=1.5),
            
            # Simple compositions
            RBF() + WhiteKernel(),
            ExpSineSquared(periodicity=1.0) + WhiteKernel(),
            RBF() + ExpSineSquared(periodicity=1.0),
            RBF() * ExpSineSquared(periodicity=1.0),
            
            # More complex
            (RBF() + ExpSineSquared(periodicity=1.0)) * ConstantKernel(),
            RBF() + RBF(),  # Different lengthscales
        ]
    
    def transfer_to_new_series(self, X: np.ndarray, y: np.ndarray, 
                               n_candidates: int = 20) -> Dict:
        """
        Use learned structural patterns to fit a new time series with transfer learning.
        
        Uses Metropolis-Hastings to sample kernel structures weighted by:
        1. Prior probability from learned PCFG
        2. Likelihood (marginal log-likelihood on new data)
        
        Args:
            X, y: New time series data
            n_candidates: Number of structures to sample and evaluate
            
        Returns:
            Dictionary with best structure, fitted GP, and diagnostic info
        """
        print(f"\nTransferring to new time series...")
        print(f"Sampling {n_candidates} kernel structures using learned prior...")
        
        # Generate candidate structures using MH sampling
        candidates = self._metropolis_hastings_sample(n_candidates)
        
        # Evaluate each candidate
        results = []
        for structure in candidates:
            try:
                kernel = structure_to_sklearn_kernel(structure)
                gp, mll = fit_gp_and_get_mll(X, y, kernel)
                
                # Calculate posterior score: prior * likelihood
                prior_log_prob = self.pcfg_prior.log_probability(structure)
                posterior_score = prior_log_prob + mll
                
                results.append({
                    'structure': structure,
                    'kernel': gp.kernel_,
                    'gp': gp,
                    'mll': mll,
                    'prior_log_prob': prior_log_prob,
                    'posterior_score': posterior_score
                })
                
                print(f"  {structure}: MLL={mll:.2f}, Prior={prior_log_prob:.2f}, Posterior={posterior_score:.2f}")
            except Exception as e:
                continue
        
        if not results:
            raise ValueError("No valid kernel structures could be fitted!")
        
        # Return best by posterior score
        best = max(results, key=lambda x: x['posterior_score'])
        
        print(f"\n✓ Best structure: {best['structure']}")
        print(f"  Marginal Log-Likelihood: {best['mll']:.2f}")
        print(f"  Prior Log-Probability: {best['prior_log_prob']:.2f}")
        print(f"  Posterior Score: {best['posterior_score']:.2f}")
        
        return best
    
    def _metropolis_hastings_sample(self, n_samples: int) -> List[KernelStructure]:
        """
        Sample kernel structures using Metropolis-Hastings with the learned PCFG as prior.
        
        This is a simplified version - in the full implementation, the proposal distribution
        would respect the grammar more carefully.
        """
        # Start with a random structure from the corpus
        if not self.corpus_structures:
            # Fall back to simple structures
            base_structures = [
                KernelStructure('RBF'),
                KernelStructure('Periodic'),
                KernelStructure('Matern'),
            ]
            return np.random.choice(base_structures, n_samples, replace=True).tolist()
        
        current = np.random.choice(self.corpus_structures)
        samples = [current]
        
        for _ in range(n_samples - 1):
            # Propose a new structure
            proposed = self._propose_structure(current)
            
            # Metropolis-Hastings acceptance
            current_log_prob = self.pcfg_prior.log_probability(current)
            proposed_log_prob = self.pcfg_prior.log_probability(proposed)
            
            acceptance_ratio = np.exp(proposed_log_prob - current_log_prob)
            
            if np.random.rand() < min(1.0, acceptance_ratio):
                current = proposed
            
            samples.append(copy.deepcopy(current))
        
        return samples
    
    def _propose_structure(self, current: KernelStructure) -> KernelStructure:
        """Propose a new structure by randomly modifying the current one"""
        # Simple proposal: randomly pick from corpus or slightly modify
        if np.random.rand() < 0.7 and self.corpus_structures:
            return np.random.choice(self.corpus_structures)
        else:
            # Create small variation
            base_types = ['RBF', 'Periodic', 'Matern']
            return KernelStructure(np.random.choice(base_types))


if __name__ == "__main__":
    print("="*80)
    print("Covariance Tree Learner - Modern Implementation")
    print("="*80)
    
    # Simple test
    X_test = np.linspace(0, 10, 50).reshape(-1, 1)
    y_test = np.sin(X_test).ravel() + 0.1 * np.random.randn(50)
    
    ctl = CovarianceTreeLearner()
    print("\nCTL initialized successfully!")
    print(f"Maximum structure depth: {ctl.max_depth}")
