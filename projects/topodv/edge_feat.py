
import torch
import torch.nn.functional as F
from einops import rearrange, einsum


def compute_angle_between_lanes(lane_points, pt_dim):
    # lane_points_1 = rearrange(lane_points_1, 'b n (p d) -> b n '
    lane_vectors = lane_points[..., -pt_dim:] - lane_points[..., :pt_dim]
    
    eps = 1e-8 
    norms = torch.norm(lane_vectors, dim=-1, keepdim=True)
    normalized_vectors = lane_vectors / (norms + eps)

    cos_sim_matrix = einsum(
        normalized_vectors,
        normalized_vectors,
        'b h1 m, b h2 m -> b h1 h2'
    )
    cos_sim_matrix = cos_sim_matrix - torch.eye(cos_sim_matrix.shape[-1], device=cos_sim_matrix.device)
    cos_sim_matrix = torch.clamp(cos_sim_matrix, -1.0, 1.0)

    # angles = torch.acos(cos_sim_matrix)  # NxN angle matrix, would gen some nan at identity places
    # sine_angles = torch.sqrt(1 - cos_sim_matrix**2 + eps)


    # return sine_angles.unsqueeze(-1)  # A0.12103527dd a singleton dimension for concatenation
    return cos_sim_matrix.unsqueeze(-1)



def compute_angle_embeddings(lane_points):
    N, K, _ = lane_points.shape

    # Step 1: Compute direction vectors
    directions = lane_points[:, -1, :2] - lane_points[:, 0, :2]  # Shape: (N, 3)

    # Step 2: Normalize direction vectors
    unit_directions = F.normalize(directions, p=2, dim=1)  # Shape: (N, 3)

    # Step 3: Compute pairwise cosine angles
    cos_angles = torch.matmul(unit_directions, unit_directions.permute(0, 2, 1)) #Shape: (N, N)

    # Step 4: Compute sine angles without explicit angle computation
    sin_angles = torch.sqrt(torch.clamp(1 - cos_angles**2, min=0.0))  # Shape: (N, N)

    # Step 5: Create angle feature matrix
    angle_embedding = torch.stack((cos_angles, sin_angles), dim=-1)  # Shape: (N, N, 2)

    return angle_embedding
