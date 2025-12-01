import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from model.DeformationField import DeformationField
from loss import get_nearest_neighbors, compute_rigidity_loss, compute_jsd_regularization

class GaussianModel:
    """
    기존 3D Gaussian Splatting 모델 (Stage 1에서 학습됨)
    """
    def __init__(self, num_points=1000):
        # 실제로는 ply 파일 등에서 로드해야 함
        self._xyz = torch.randn(num_points, 3).cuda() # 초기 3D 위치
        self._opacity = torch.rand(num_points, 1).cuda()
        self._scaling = torch.rand(num_points, 3).cuda()
        self._rotation = torch.rand(num_points, 4).cuda()
        self._features_dc = torch.rand(num_points, 1, 3).cuda()
        
    def get_xyz(self):
        return self._xyz
    
class Renderer:
    """
    Differentiable Renderer (Gaussian Splatting Rasterizer)
    """
    def render_batch(self, xyz_deformed, opacity, scaling, rotation, features, cameras):
        # Input: 변형된 3D 정보와 카메라
        # Output: 렌더링된 이미지 시퀀스 (Batch, C, H, W)
        # 실제 구현: diff-gaussian-rasterization 라이브러리 사용
        
        # Mock Output: 그래디언트 흐름을 위한 임시 텐서
        batch_size = len(cameras)
        return xyz_deformed.mean() * torch.randn(batch_size, 3, 256, 256, device=xyz_deformed.device).cuda()
    
class GuidanceModel:
    """
    Score Distillation (SDS/CSD) 가이던스 모델 (Video + Image DM)
    """
    def __init__(self):
        print("Loading Video & Image Diffusion Models...")
        
    def compute_guidance_gradients(self, rendered_video, text_prompt):
        """
        렌더링된 비디오를 입력받아 Diffusion Model을 통해 Loss(Gradient)를 계산
        Appendix D.2, Eq (26) CSD Loss 참고 [cite: 855]
        """
        # 실제 구현: 
        # 1. 렌더링 이미지에 노이즈 추가
        # 2. UNet에 입력하여 노이즈 예측
        # 3. 예측된 노이즈와 실제 노이즈 차이(SDS) 혹은 Classifier Score(CSD) 계산
        
        # Mock Loss: 역전파를 위해 렌더링 결과의 평균을 반환
        return rendered_video.mean() ** 2

class SceneCamera:
    """카메라 포즈 관리"""
    pass

def train():
    iterations = 400000
    lr_phi = 0.001
    lambda_rigidity = 100.0
    lambda_jsd = 30.0
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # stage 1
    static_gaussians = GaussianModel().get_xyz()

    # stage 2
    deformation_net = DeformationField().to(device)

    optimizer = optim.Adam(deformation_net.parameters(), lr=lr_phi)

    base_nearest_indices = get_nearest_neighbors(static_gaussians)

    with torch.no_grad():
        initial_mean = static_gaussians.mean(dim=0)
        initial_var = static_gaussians.var(dim=0, unbiased=False)
    
    guidance = GuidanceModel()
    renderer = Renderer()

    for step in range(iterations):
        optimizer.zero_grad()

        fps = np.random.choice([4, 8, 12], p=[0.81, 0.14, 0.05])

        video_len_in_sec = 16 / fps
        start_time = np.random.uniform(0, 1.0 - video_len_in_sec/4.0)

        time_steps = torch.linspace(start_time, start_time + video_len_in_sec/4.0, 16).to(device)

        N = static_gaussians.shape[0]

        batch_xyz = static_gaussians.unsqueeze(0).repeat(16, 1, 1).view(-1, 3)
        batch_t = time_steps.view(16, 1, 1).repeat(1, N, 1).view(-1, 1)

        mlp_input = torch.cat([batch_xyz, batch_t], dim=-1)

        delta = deformation_net(mlp_input)
        deformed_xyz = batch_xyz + delta

        # ----------------------------------------
        # C. 렌더링 (Rendering)
        # ----------------------------------------
        # 변형된 가우시안을 다시 (16, N, 3)으로 복원하여 프레임별 렌더링
        deformed_xyz_reshaped = deformed_xyz.view(16, N, 3)
        dummy_cameras = [None] * 16
        
        # (Abstraction) 16장의 이미지 렌더링
        # 실제로는 각 프레임마다 Dynamic Camera를 적용해야 함 (Appendix C.6) [cite: 716]
        rendered_images = renderer.render_batch(deformed_xyz_reshaped, opacity=None, scaling=None, rotation=None, features=None, cameras=dummy_cameras)

        # ----------------------------------------
        # D. Loss 계산
        # ----------------------------------------
        loss = 0
        
        # 1. Guidance Loss (Video + Image DM) [cite: 214]
        # Video DM이 생성하는 시간적 일관성 + Image DM이 보정하는 퀄리티
        guidance_loss = guidance.compute_guidance_gradients(rendered_images, "A cat running")
        loss += guidance_loss
        
        # (16, 1) -> (16, N) -> (16*N, 1)
        offset = (torch.arange(16, device=device) * N).view(-1, 1).repeat(1, N).view(-1, 1)
        # (N, k) -> (16*N, k)
        expanded_indices = base_nearest_indices.repeat(16, 1)
        # 최종 인덱스: (16*N, k)
        batch_nearest_indices = expanded_indices + offset

        # 2. Rigidity Loss (Appendix C.4) [cite: 658]
        # 배치 전체(16프레임 * N개 점)에 대해 계산
        # nearest_indices는 (N, 40)이므로, 이를 (16*N, 40)으로 확장해서 적용해야 함
        
        # 단순화를 위해 여기서는 각 프레임별 평균을 내거나, flatten 상태에서 계산
        # (확장을 위한 인덱스 조작 필요, 여기선 개념적으로만 작성)
        rig_loss = compute_rigidity_loss(delta, batch_nearest_indices) 
        loss += lambda_rigidity * rig_loss

        # 3. JSD Regularization (Appendix C.5) [cite: 682]
        # 각 프레임별로 분포가 초기 상태와 비슷한지 체크
        jsd_loss = 0
        for f in range(16):
            frame_xyz = deformed_xyz_reshaped[f] # (N, 3)
            jsd_loss += compute_jsd_regularization(frame_xyz, initial_mean, initial_var)
        
        loss += lambda_jsd * (jsd_loss / 16.0) # 프레임 평균

        # ----------------------------------------
        # E. 최적화 (Optimization)
        # ----------------------------------------
        loss.backward()
        optimizer.step()

        if step % 10000 == 0:
            print(f"Step {step}: Loss {loss.item()}")


if __name__ == '__main__':
    train()