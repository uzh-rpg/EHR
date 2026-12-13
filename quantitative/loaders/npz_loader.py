"""
FLAME parameter loader and mesh reconstruction.

Loads NPZ files containing FLAME parameters and reconstructs 3D vertices
using the FLAME model forward pass.
"""

import os
import sys
import numpy as np
import torch
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

# Add project root to path for imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


@dataclass
class FLAMEParams:
    """Container for FLAME parameters."""
    shape: np.ndarray      # (1, 300)
    exp: np.ndarray        # (1, 100)
    head_pose: np.ndarray  # (1, 3)
    jaw_pose: np.ndarray   # (1, 3)
    neck_pose: np.ndarray  # (1, 3)
    eye_pose: np.ndarray   # (1, 6)
    cam: np.ndarray        # (1, 6)
    fov: np.ndarray        # (1,)

    @classmethod
    def from_npz(cls, npz_path: str) -> 'FLAMEParams':
        """Load parameters from NPZ file. Handles missing optional fields."""
        data = np.load(npz_path, allow_pickle=True)

        # Required fields
        shape = data['shape']
        exp = data['exp']
        head_pose = data['head_pose']
        jaw_pose = data['jaw_pose']

        # Optional fields with defaults
        neck_pose = data['neck_pose'] if 'neck_pose' in data.files else np.zeros((1, 3), dtype=np.float32)
        eye_pose = data['eye_pose'] if 'eye_pose' in data.files else np.zeros((1, 6), dtype=np.float32)
        cam = data['cam'] if 'cam' in data.files else np.zeros((1, 6), dtype=np.float32)
        fov = data['fov'] if 'fov' in data.files else np.array([45.0], dtype=np.float32)

        return cls(
            shape=shape,
            exp=exp,
            head_pose=head_pose,
            jaw_pose=jaw_pose,
            neck_pose=neck_pose,
            eye_pose=eye_pose,
            cam=cam,
            fov=fov,
        )


class FLAMELoader:
    """
    Loads FLAME parameters from NPZ files and reconstructs 3D meshes.

    Uses the FLAME model to convert parameters to 5023 vertices.
    """

    def __init__(self, config_path: Optional[str] = None, device: str = 'cuda:0'):
        """
        Initialize FLAME loader.

        Args:
            config_path: Path to config.json. If None, uses default project config.
            device: Torch device for FLAME model
        """
        self.device = device
        self._flame = None
        self._config = None

        # Load config
        if config_path is None:
            config_path = os.path.join(PROJECT_ROOT, 'config.json')

        if os.path.exists(config_path):
            import json
            with open(config_path, 'r') as f:
                self._config = json.load(f)
        else:
            raise FileNotFoundError(f"Config file not found: {config_path}")

    def _init_flame(self):
        """Lazy initialization of FLAME model."""
        if self._flame is not None:
            return

        from submodules.flame_lib.FLAME import FLAME

        # Create config object for FLAME
        class FLAMEConfig:
            def __init__(self, cfg_dict, project_root):
                # Resolve paths relative to project root
                self.flame_model_path = os.path.join(project_root, cfg_dict['flame_model_path'])
                self.flame_lmk_embedding_path = os.path.join(project_root, cfg_dict['flame_lmk_embedding_path'])
                self.shape_params = 300
                self.expression_params = 100

        flame_config = FLAMEConfig(self._config, PROJECT_ROOT)
        self._flame = FLAME(flame_config).to(self.device)
        self._flame.eval()

    def load_params(self, npz_path: str) -> FLAMEParams:
        """
        Load FLAME parameters from NPZ file.

        Args:
            npz_path: Path to NPZ file

        Returns:
            FLAMEParams dataclass with all parameters
        """
        return FLAMEParams.from_npz(npz_path)

    def reconstruct_vertices(self, params: FLAMEParams) -> np.ndarray:
        """
        Reconstruct 3D vertices from FLAME parameters.

        Args:
            params: FLAMEParams dataclass

        Returns:
            vertices: Shape (5023, 3) array of 3D vertex positions
        """
        self._init_flame()

        with torch.no_grad():
            # Convert to tensors
            shape = torch.from_numpy(params.shape).float().to(self.device)
            exp = torch.from_numpy(params.exp).float().to(self.device)
            head_pose = torch.from_numpy(params.head_pose).float().to(self.device)
            jaw_pose = torch.from_numpy(params.jaw_pose).float().to(self.device)
            neck_pose = torch.from_numpy(params.neck_pose).float().to(self.device)
            eye_pose = torch.from_numpy(params.eye_pose).float().to(self.device)

            # Forward pass
            vertices, _, _ = self._flame(
                shape_params=shape,
                expression_params=exp,
                head_pose_params=head_pose,
                jaw_pose_params=jaw_pose,
                neck_pose_params=neck_pose,
                eye_pose_params=eye_pose,
            )

            # Convert to numpy, squeeze batch dimension
            vertices = vertices.cpu().numpy()[0]  # (5023, 3)

        return vertices

    def load_and_reconstruct(self, npz_path: str) -> Tuple[FLAMEParams, np.ndarray]:
        """
        Load NPZ file and reconstruct FLAME vertices.

        Args:
            npz_path: Path to NPZ file

        Returns:
            params: FLAMEParams dataclass
            vertices: Shape (5023, 3) array of 3D vertex positions
        """
        params = self.load_params(npz_path)
        vertices = self.reconstruct_vertices(params)
        return params, vertices

    def load_sequence(self, npz_dir: str, pattern: str = "frame_*_fit_*.npz") -> Dict[int, Tuple[FLAMEParams, np.ndarray]]:
        """
        Load all NPZ files from a directory.

        Args:
            npz_dir: Directory containing NPZ files
            pattern: Glob pattern for NPZ files

        Returns:
            Dict mapping frame index to (params, vertices) tuples
        """
        import glob
        import re

        npz_files = sorted(glob.glob(os.path.join(npz_dir, pattern)))
        results = {}

        for npz_path in npz_files:
            # Extract frame number from filename
            filename = os.path.basename(npz_path)
            match = re.search(r'(\d+)', filename)
            if match:
                frame_idx = int(match.group(1))
                params, vertices = self.load_and_reconstruct(npz_path)
                results[frame_idx] = (params, vertices)

        return results
