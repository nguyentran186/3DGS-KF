#
# Geometry-Aware Uncertainty Kalman Optimization for 3DGS
# Utilities for Kalman filter-based Gaussian position updates
#

import torch
import torch.nn.functional as F


def initialize_gaussian_covariance(xyz, cameras, p_init=0.1, p_min=0.001):
    """
    Initialize Kalman covariance for Gaussian positions based on geometric observability.
    
    Args:
        xyz: Gaussian positions [N, 3]
        cameras: List of Camera objects
        p_init: Initial uncertainty scale
        p_min: Minimum uncertainty to prevent overconfidence
    
    Returns:
        P: Initial covariance matrices [N, 3, 3]
    """
    N = xyz.shape[0]
    device = xyz.device
    
    # Initialize with isotropic uncertainty
    P = torch.ones((N, 3, 3), device=device) * p_init
    
    # Clamp diagonal to prevent extreme values
    for i in range(3):
        P[:, i, i] = torch.clamp(P[:, i, i], min=p_min, max=p_init)
    
    return P
    
    return P


def compute_projection_jacobian(xyz, camera):
    """
    Compute the Jacobian of the projection function w.r.t. 3D position.
    
    For a pinhole camera: u = f * X/Z, v = f * Y/Z
    
    Args:
        xyz: Gaussian positions [N, 3]
        camera: Camera object with world_view_transform, projection_matrix, etc.
    
    Returns:
        J: Projection Jacobian [N, 2, 3]
    """
    device = xyz.device
    
    # Transform to camera space
    # world_view_transform is [4, 4], we need to apply it to points
    w2v = camera.world_view_transform[:3, :3].T  # [3, 3] rotation
    t = camera.world_view_transform[:3, 3]      # [3] translation
    
    # Camera space position: X_cam = R^T * (X_world - t) = R^T * X_world - R^T * t
    # But the matrix is already world-to-view, so: X_cam = w2v[:3,:3] @ xyz + t
    xyz_cam = torch.matmul(xyz, w2v) + t  # [N, 3]
    
    X = xyz_cam[:, 0]
    Y = xyz_cam[:, 1]
    Z = xyz_cam[:, 2]
    
    # Avoid division by zero
    Z = torch.clamp(Z, min=1e-6)
    
    # Get focal length from projection matrix
    # Projection matrix: P[0,0] = 2*near/(right-left) ≈ f_x
    # For symmetric frustum: f_x = width / (2 * tan(fov_x/2))
    fx = camera.image_width / (2 * torch.tensor(camera.FoVx).tan().to(device))
    fy = camera.image_height / (2 * torch.tensor(camera.FoVy).tan().to(device))
    
    # Jacobian of perspective projection:
    # u = fx * X / Z,  v = fy * Y / Z
    # du/dX = fx / Z,    du/dY = 0,      du/dZ = -fx * X / Z^2
    # dv/dX = 0,         dv/dY = fy / Z, dv/dZ = -fy * Y / Z^2
    
    J = torch.zeros((xyz.shape[0], 2, 3), device=device)
    
    J[:, 0, 0] = fx / Z           # du/dX
    J[:, 0, 2] = -fx * X / (Z * Z)  # du/dZ
    
    J[:, 1, 1] = fy / Z           # dv/dY
    J[:, 1, 2] = -fy * Y / (Z * Z)  # dv/dZ
    
    return J


def compute_camera_pose_jacobian(xyz, camera, sigma_c=0.01):
    """
    Compute Jacobian of projected position w.r.t. camera pose parameters.
    
    Camera pose is parameterized as 6D tangent space: [t_x, t_y, t_z, omega_x, omega_y, omega_z]
    
    Args:
        xyz: Gaussian positions [N, 3]
        camera: Camera object
        sigma_c: Camera pose uncertainty scale
    
    Returns:
        J_c: Camera pose Jacobian [N, 2, 6]
        Sigma_c: Camera pose covariance [6, 6]
    """
    device = xyz.device
    
    # Handle edge case: empty tensor
    if xyz.numel() == 0:
        return torch.zeros((0, 2, 6), device=device), torch.eye(6, device=device) * sigma_c
    
    # Ensure xyz is 2D
    if xyz.dim() == 1:
        xyz = xyz.unsqueeze(0)
    
    N = xyz.shape[0]
    
    # Transform to camera space
    w2v = camera.world_view_transform[:3, :3].T
    t = camera.world_view_transform[:3, 3]
    
    xyz_cam = torch.matmul(xyz, w2v) + t  # [N, 3]
    
    # Extract coordinates safely
    X = xyz_cam[:, 0]  # [N]
    Y = xyz_cam[:, 1]  # [N]
    Z = xyz_cam[:, 2]  # [N]
    Z = torch.clamp(Z, min=1e-6)
    
    fx = camera.image_width / (2 * torch.tensor(camera.FoVx).tan().to(device))
    fy = camera.image_height / (2 * torch.tensor(camera.FoVy).tan().to(device))
    
    # Jacobian w.r.t. camera pose (6D: translation + rotation)
    J_c = torch.zeros((N, 2, 6), device=device)
    
    # Translation part (first 3 columns)
    J_c[:, 0, 0] = -fx / Z              # du/dt_x
    J_c[:, 0, 2] = fx * X / (Z * Z)     # du/dt_z
    
    J_c[:, 1, 1] = -fy / Z              # dv/dt_y
    J_c[:, 1, 2] = fy * Y / (Z * Z)     # dv/dt_z
    
    # Rotation part (last 3 columns)
    J_c[:, 0, 3] = -fx * Y / (Z * Z)    # du/domega_x
    J_c[:, 1, 3] = fy * (1.0 + Y * Y / (Z * Z))  # dv/domega_x
    
    J_c[:, 0, 4] = fx * (1.0 + X * X / (Z * Z))  # du/domega_y
    J_c[:, 1, 4] = fy * X * Y / (Z * Z)  # dv/domega_y
    
    J_c[:, 0, 5] = -fx * Y / Z          # du/domega_z
    J_c[:, 1, 5] = fy * X / Z           # dv/domega_z
    
    # Camera pose covariance (diagonal for simplicity)
    Sigma_c = torch.eye(6, device=device) * sigma_c
    
    return J_c, Sigma_c


def compute_geometric_information(xyz, cameras, xyz_to_cam=None):
    """
    Compute geometric information matrix for each Gaussian.
    
    This measures how well the camera configuration constrains each Gaussian's 3D position.
    
    Args:
        xyz: Gaussian positions [N, 3]
        cameras: List of Camera objects
        xyz_to_cam: Optional mapping from Gaussian index to observing cameras
    
    Returns:
        I_geo: Geometric information matrices [N, 3, 3]
        P_geo: Geometric covariance matrices [N, 3, 3]
    """
    N = xyz.shape[0]
    device = xyz.device
    
    I_geo = torch.zeros((N, 3, 3), device=device)
    
    for cam in cameras:
        # Compute projection Jacobian for all Gaussians
        J = compute_projection_jacobian(xyz, cam)  # [N, 2, 3]
        
        # Weight by inverse distance (closer cameras provide better constraints)
        cam_center = cam.camera_center  # [3]
        distances = torch.norm(xyz - cam_center, dim=1)  # [N]
        distances = torch.clamp(distances, min=1.0)
        weights = 1.0 / distances  # [N]
        
        # Accumulate information: J^T @ J weighted
        # J is [N, 2, 3], we want J^T @ J for each Gaussian
        J_T = J.transpose(1, 2)  # [N, 3, 2]
        J_TJ = torch.matmul(J_T, J)  # [N, 3, 3]
        
        # Weight by visibility (simple distance-based for now)
        I_geo += J_TJ * weights.view(-1, 1, 1)
    
    # Regularize and invert to get covariance
    eps = 1e-6
    I_reg = I_geo + eps * torch.eye(3, device=device).unsqueeze(0)
    
    # Use pseudo-inverse for numerical stability
    try:
        P_geo = torch.linalg.inv(I_reg)
    except:
        P_geo = torch.linalg.pinv(I_reg)
    
    return I_geo, P_geo


def kalman_update_position(xyz, P, residual, H, R, Q=None):
    """
    Perform Kalman update for Gaussian positions.
    
    Args:
        xyz: Current position estimate [N, 3]
        P: Current covariance [N, 3, 3]
        residual: Image residual [N, m] where m is measurement dimension
        H: Measurement Jacobian [N, m, 3]
        R: Measurement noise covariance [N, m, m] or [m, m]
        Q: Process noise [3, 3] (optional, for prediction step)
    
    Returns:
        xyz_new: Updated positions [N, 3]
        P_new: Updated covariance [N, 3, 3]
        K: Kalman gain [N, 3, m]
    """
    N = xyz.shape[0]
    device = xyz.device
    
    # Handle batched or shared measurement noise
    if R.dim() == 2:
        R = R.unsqueeze(0).expand(N, -1, -1)  # [N, m, m]
    
    # Predicted state (for static scene, just use current estimate)
    xyz_pred = xyz
    P_pred = P
    if Q is not None:
        P_pred = P + Q.unsqueeze(0)
    
    # Innovation covariance: S = H @ P @ H^T + R
    H_T = H.transpose(1, 2)  # [N, 3, m]
    HPH = torch.matmul(torch.matmul(H, P_pred), H_T)  # [N, m, m]
    S = HPH + R  # [N, m, m]
    
    # Kalman gain: K = P @ H^T @ S^{-1}
    try:
        S_inv = torch.linalg.inv(S)
    except:
        S_inv = torch.linalg.pinv(S)
    
    K = torch.matmul(torch.matmul(P_pred, H_T), S_inv)  # [N, 3, m]
    
    # Update state: x_new = x + K @ residual
    # residual is [N, m], K is [N, 3, m]
    update = torch.matmul(K, residual.unsqueeze(-1)).squeeze(-1)  # [N, 3]
    xyz_new = xyz_pred + update
    
    # Joseph form covariance update (more numerically stable)
    # P_new = (I - K @ H) @ P @ (I - K @ H)^T + K @ R @ K^T
    I_3 = torch.eye(3, device=device).unsqueeze(0)  # [1, 3, 3]
    KH = torch.matmul(K, H)  # [N, 3, 3]
    I_KH = I_3 - KH  # [N, 3, 3]
    
    I_KH_P = torch.matmul(I_KH, P_pred)  # [N, 3, 3]
    P_new = torch.matmul(I_KH_P, I_KH.transpose(1, 2))  # [N, 3, 3]
    
    KRK = torch.matmul(torch.matmul(K, R), K.transpose(1, 2))  # [N, 3, 3]
    P_new = P_new + KRK
    
    return xyz_new, P_new, K


def kalman_predict(xyz, P, Q):
    """
    Kalman prediction step for static scene (random walk model).
    
    Args:
        xyz: Current state [N, 3]
        P: Current covariance [N, 3, 3]
        Q: Process noise [3, 3]
    
    Returns:
        xyz_pred: Predicted state [N, 3]
        P_pred: Predicted covariance [N, 3, 3]
    """
    xyz_pred = xyz
    P_pred = P + Q.unsqueeze(0)
    return xyz_pred, P_pred


def compute_measurement_jacobian_from_renderer(
    xyz, 
    viewpoint_camera, 
    pc, 
    pipe, 
    bg_color,
    patch_size=3,
    separate_sh=False
):
    """
    Compute measurement Jacobian using the differentiable renderer.
    
    This computes d(rendered_pixels)/d(xyz) for each Gaussian.
    
    Args:
        xyz: Gaussian positions [N, 3]
        viewpoint_camera: Camera to render from
        pc: GaussianModel object
        pipe: Pipeline parameters
        bg_color: Background color [3]
        patch_size: Size of image patch around each projected Gaussian
        separate_sh: Whether to use separate SH handling
    
    Returns:
        H: Measurement Jacobian [N, m, 3] where m = patch_size^2 * 3 (RGB)
        residual: Image residual [N, m]
        valid_mask: Boolean mask for visible Gaussians [N]
    """
    from gaussian_renderer import render
    
    device = xyz.device
    N = xyz.shape[0]
    
    # Render the scene
    render_pkg = render(
        viewpoint_camera, 
        pc, 
        pipe, 
        bg_color, 
        separate_sh=separate_sh
    )
    
    rendered_image = render_pkg["render"]  # [3, H, W]
    gt_image = viewpoint_camera.original_image  # [3, H, W]
    
    # Get screen-space positions and their gradients
    screenspace_points = render_pkg["viewspace_points"]  # [N, 3]
    radii = render_pkg["radii"]  # [N]
    visibility_filter = render_pkg["visibility_filter"]  # [K] indices
    
    # Compute image residual
    image_residual = gt_image - rendered_image  # [3, H, W]
    
    # For visible Gaussians, extract local residuals and compute Jacobians
    valid_mask = torch.zeros(N, dtype=torch.bool, device=device)
    valid_mask[visibility_filter] = True
    
    # Get 2D positions for visible Gaussians
    visible_indices = visibility_filter
    if len(visible_indices) == 0:
        # No visible Gaussians
        m = patch_size * patch_size * 3
        H = torch.zeros((N, m, 3), device=device)
        residual = torch.zeros((N, m), device=device)
        return H, residual, valid_mask
    
    # For efficiency, we'll use the gradient from backprop
    # screenspace_points has requires_grad=True
    # We can compute d(loss)/d(xyz) and use chain rule
    
    # Simple approach: use finite differences for Jacobian
    # More efficient: use autograd on the renderer output
    
    # For now, return placeholder - actual implementation needs careful handling
    # of the renderer's gradient computation
    
    m = patch_size * patch_size * 3
    H = torch.zeros((N, m, 3), device=device)
    residual = torch.zeros((N, m), device=device)
    
    # Extract residuals at projected locations for visible Gaussians
    screenspace_2D = screenspace_points[visible_indices, :2]  # [K, 2]
    
    for idx, gaussian_idx in enumerate(visible_indices):
        # Get 2D position (in pixel coordinates)
        px, py = screenspace_2D[idx]
        px, py = int(px.item()), int(py.item())
        
        # Check bounds
        if px < 0 or px >= viewpoint_camera.image_width or \
           py < 0 or py >= viewpoint_camera.image_height:
            continue
        
        # Extract patch
        half = patch_size // 2
        y_min, y_max = max(0, py - half), min(viewpoint_camera.image_height, py + half + 1)
        x_min, x_max = max(0, px - half), min(viewpoint_camera.image_width, px + half + 1)
        
        patch_residual = image_residual[:, y_min:y_max, x_min:x_max]  # [3, h, w]
        residual[gaussian_idx, :patch_residual.numel()] = patch_residual.flatten()
    
    return H, residual, valid_mask


def create_process_noise(q_value=1e-6):
    """
    Create process noise covariance matrix.
    
    Args:
        q_value: Process noise scale
    
    Returns:
        Q: Process noise covariance [3, 3]
    """
    return torch.eye(3) * q_value


def create_measurement_noise(sigma_image=0.01, sigma_c=0.01, J_c=None):
    """
    Create measurement noise covariance.
    
    Args:
        sigma_image: Image observation noise
        sigma_c: Camera pose noise scale
        J_c: Camera pose Jacobian (optional)
    
    Returns:
        R: Measurement noise covariance
    """
    device = sigma_image if isinstance(sigma_image, torch.Tensor) else torch.device('cpu')
    if isinstance(sigma_image, (int, float)):
        sigma_image = torch.tensor(sigma_image)
    
    # Base image noise
    R_image = torch.eye(2) * (sigma_image ** 2)
    
    # Add camera pose uncertainty if provided
    if J_c is not None:
        Sigma_c = torch.eye(6, device=device) * (sigma_c ** 2)
        R_cam = J_c @ Sigma_c @ J_c.T
        R_image = R_image + R_cam
    
    return R_image
