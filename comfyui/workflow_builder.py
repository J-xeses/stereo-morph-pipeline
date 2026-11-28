"""
Blender depth/normal pass + 피사체 참조 이미지를 받아 ComfyUI "API 포맷" 워크플로우
JSON을 조립한다. 이 JSON을 ComfyUI 서버(Colab에서 실행 중)의 `/prompt` 엔드포인트로
POST하면 생성이 큐에 들어간다.

⚠️ 노드 타입 이름(class_type)은 ComfyUI 코어 + 커스텀 노드팩 버전에 따라 바뀐다.
이 파일은 "설계도"이며, Colab에서 실제 설치된 노드팩의 node_type을 `--list-nodes`로
확인해 맞춰야 한다 (colab/stereo_morph_pipeline.ipynb 의 검증 셀 참고).

2026-10-24 백엔드 교체 — SD1.5+AnimateDiff+수동IPAdapter 조합(아래 `build_workflow`,
레거시로 보존)은 베이스라인 자체가 depth 회전을 전혀 반영 못 해 FaceID 검증 전에
중단됨(project_periodic_direction_research 10/22~24 기록). 신규 기본 경로는
`build_workflow_vace` — Wan2.1-VACE-1.3B, **커스텀 노드팩 불필요**(ComfyUI 코어에
`WanVaceToVideo` 노드가 이미 포함돼 있음, comfy-core 0.3.34+ 확인됨 — 공식 템플릿
https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/video_wan_vace_14B_v2v.json
및 ComfyUI 소스 comfy_extras/nodes_wan.py 의 WanVaceToVideo.define_schema 직접 확인,
입력 이름 positive/negative/vae/width/height/length/batch_size/strength/
control_video/control_masks/reference_image 전부 소스 코드로 재확인됨 — 추측 아님).
reference_image(피사체 참조) + control_video(Blender depth 시퀀스)를 한 노드에서
동시에 받고, `strength`(= 커뮤니티에서 "Reference Strength"라 부르는 값, 1.0~1.5
권장)로 정체성 고정 강도를 조절한다 — IP-Adapter처럼 별도 노드체인을 안 걸어도 됨.
VideoHelperSuite(VHS_LoadImagesPath/VHS_VideoCombine)는 그대로 재사용.

필요 커스텀 노드팩 (build_workflow_vace만 쓸 경우):
  - ComfyUI-VideoHelperSuite    (이미지 시퀀스 로드/영상 합성) — 이것만 있으면 됨

필요 커스텀 노드팩 (레거시 build_workflow, SD1.5 백엔드):
  - ComfyUI-AnimateDiff-Evolved
  - ComfyUI-VideoHelperSuite
  - ComfyUI-Advanced-ControlNet
  - ComfyUI_IPAdapter_plus      (use_ip_adapter_faceid=True일 때만 필요)
"""
from __future__ import annotations

import json
import math
import os


def build_workflow(
    shot_id: str,
    depth_pass_dir: str,
    subject_image_path: str,
    positive_prompt: str,
    negative_prompt: str = "blurry, distorted anatomy, extra limbs, low quality",
    frame_count: int = 36,
    fps: int = 24,
    checkpoint_name: str = "v1-5-pruned-emaonly.safetensors",
    controlnet_name: str = "control_v11f1p_sd15_depth.pth",
    denoise: float = 0.75,
    steps: int = 20,
    cfg: float = 7.0,
    seed: int = 0,
    use_ip_adapter_faceid: bool = False,
    ip_adapter_faceid_model: str = "ip-adapter-faceid_sd15.bin",
    ip_adapter_faceid_lora: str = "ip-adapter-faceid_sd15_lora.safetensors",
    ip_adapter_weight: float = 0.8,
    ip_adapter_clip_vision_name: str = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
) -> dict:
    """ComfyUI API 포맷(dict[node_id] = {class_type, inputs}) 워크플로우를 반환.

    use_ip_adapter_faceid=True면 노드 15~19(LoraLoaderModelOnly → IPAdapterModelLoader
    → IPAdapterInsightFaceLoader → CLIPVisionLoader → IPAdapterFaceID)을 추가해 체크포인트
    모델을 패치하고,
    AnimateDiff 로더(노드 9)가 그 패치된 모델을 받도록 다시 연결한다. 참조 얼굴 이미지는
    subject_image_path와 동일한 이미지(노드 "7")를 그대로 재사용 — 피사체 사진 1장이면
    충분, 별도 얼굴 크롭 이미지를 또 준비할 필요 없음.
    """

    workflow = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint_name},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": positive_prompt, "clip": ["1", 1]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt, "clip": ["1", 1]},
        },
        "4": {
            # VideoHelperSuite: 지정 폴더의 PNG 시퀀스를 프레임 배치로 로드
            "class_type": "VHS_LoadImagesPath",
            "inputs": {
                "directory": depth_pass_dir,
                "image_load_cap": frame_count,
                "skip_first_images": 0,
            },
        },
        "5": {
            # 코어 ControlNetLoader는 AnimateDiff 컨텍스트 윈도우(슬라이딩)를
            # 지원 안 함 — Advanced-ControlNet(Kosinkadink)의 Advanced 로더/적용
            # 노드로 교체.
            "class_type": "ACN_ControlNetLoaderAdvanced",
            "inputs": {"cnet": controlnet_name},
        },
        "6": {
            "class_type": "ACN_AdvancedControlNetApply",
            "inputs": {
                "positive": ["2", 0],
                "negative": ["3", 0],
                "control_net": ["5", 0],
                "image": ["4", 0],
                "strength": 1.0,
                "start_percent": 0.0,
                "end_percent": 1.0,
            },
        },
        "7": {
            "class_type": "LoadImage",
            "inputs": {"image": os.path.basename(subject_image_path)},
        },
        "8": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["7", 0], "vae": ["1", 2]},
        },
        "13": {
            # 피사체 이미지는 1장뿐이라 VAEEncode 출력도 배치 1 — AnimateDiff가
            # 36프레임 전체(=ControlNet depth 배치 크기)를 생성하려면 latent도
            # 같은 배치 크기로 복제해야 함. 이게 없으면 배치 크기 불일치로
            # 샘플링이 깨져 완전 노이즈가 나온다.
            "class_type": "RepeatLatentBatch",
            "inputs": {"samples": ["8", 0], "amount": frame_count},
        },
        "14": {
            # mm_sd_v15_v2 모션모듈은 컨텍스트 윈도우 없이 최대 32프레임까지만 처리
            # 가능 — 그 이상(긴 롱테이크 등)은 슬라이딩 윈도우로 잘라서 처리해야 함.
            "class_type": "ADE_AnimateDiffUniformContextOptions",
            "inputs": {
                "context_length": 16,
                "context_stride": 1,
                "context_overlap": 4,
                "context_schedule": "uniform",
                "closed_loop": False,
                "fuse_method": "pyramid",
            },
        },
        "9": {
            # AnimateDiff-Evolved 모션 모듈 — 배치 전체에 시간적 일관성 부여
            "class_type": "ADE_AnimateDiffLoaderGen1",
            "inputs": {
                "model": ["1", 0],
                "model_name": "mm_sd_v15_v2.ckpt",
                "beta_schedule": "sqrt_linear (AnimateDiff)",
                "context_options": ["14", 0],
            },
        },
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["9", 0],
                "positive": ["6", 0],
                "negative": ["6", 1],
                "latent_image": ["13", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": denoise,
            },
        },
        "11": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["10", 0], "vae": ["1", 2]},
        },
        "12": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["11", 0],
                "frame_rate": fps,
                "filename_prefix": f"morph_{shot_id}",
                "format": "video/h264-mp4",
                "pingpong": False,
                "save_output": True,
                "loop_count": 0,
            },
        },
    }

    if use_ip_adapter_faceid:
        workflow["15"] = {
            # FaceID 전용 LoRA — 체크포인트 모델에 직접 적용(CLIP은 안 건드림)
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": ip_adapter_faceid_lora,
                "strength_model": 1.0,
            },
        }
        workflow["16"] = {
            "class_type": "IPAdapterModelLoader",
            "inputs": {"ipadapter_file": ip_adapter_faceid_model},
        }
        workflow["17"] = {
            # provider CPU — insightface 얼굴 임베딩 추출은 T4 VRAM을 안 먹음.
            # 2026-10-28: 클래스명이 "InsightFaceLoader"가 아니라 "IPAdapterInsightFaceLoader"임
            # (cubiq/ComfyUI_IPAdapter_plus의 IPAdapterPlus.py NODE_CLASS_MAPPINGS 직접 확인,
            # Colab (검증) 셀에서 "이름이 다름" 경고로 실측 발견) — model_name도 필수 입력이라
            # 빠지면 노드가 실패한다.
            "class_type": "IPAdapterInsightFaceLoader",
            "inputs": {"provider": "CPU", "model_name": "buffalo_l"},
        }
        workflow["19"] = {
            # 2026-10-28: IPAdapterFaceID가 "Missing CLIPVision model." 로 실패(Colab 실측) —
            # IPAdapterAdvanced.apply_ipadapter가 clip_vision을 무조건 요구함(FaceID도 예외
            # 아님, cubiq 소스 확인). ip-adapter-faceid_sd15.bin 자체엔 clip vision 가중치가
            # 안 들어있어서 IPAdapterModelLoader만으론 못 채움 — 별도 로더 필요.
            "class_type": "CLIPVisionLoader",
            "inputs": {"clip_name": ip_adapter_clip_vision_name},
        }
        workflow["18"] = {
            # 참조 얼굴 이미지는 피사체 사진(노드 7) 재사용 — 매 프레임 이 정체성을
            # 기억하도록 모델을 패치, 그 패치된 모델을 AnimateDiff 로더로 넘긴다.
            "class_type": "IPAdapterFaceID",
            "inputs": {
                "model": ["15", 0],
                "ipadapter": ["16", 0],
                "insightface": ["17", 0],
                "clip_vision": ["19", 0],
                "image": ["7", 0],
                "weight": ip_adapter_weight,
                "weight_faceidv2": 1.0,
                "weight_type": "linear",
                "combine_embeds": "concat",
                "start_at": 0.0,
                "end_at": 1.0,
                "embeds_scaling": "V only",
            },
        }
        workflow["9"]["inputs"]["model"] = ["18", 0]

    return workflow


def build_workflow_vace(
    shot_id: str,
    depth_pass_dir: str,
    subject_image_path: str,
    positive_prompt: str,
    negative_prompt: str = "blurry, distorted anatomy, extra limbs, low quality",
    frame_count: int = 36,
    fps: int = 24,
    width: int = 480,
    height: int = 640,
    reference_strength: float = 1.2,
    mask_pass_dir: str | None = None,
    diffusion_model_name: str = "wan2.1_vace_1.3B_fp16.safetensors",
    vae_name: str = "wan_2.1_vae.safetensors",
    clip_name: str = "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    model_shift: float = 8.0,
    steps: int = 20,
    cfg: float = 6.0,
    sampler_name: str = "uni_pc",
    scheduler: str = "simple",
    seed: int = 0,
) -> dict:
    """Wan2.1-VACE 백엔드 ComfyUI API 포맷 워크플로우.

    width/height=480x640(3:4)은 blender/apply_camera_path.py의 기본 렌더 해상도
    768x1024(역시 3:4)과 종횡비를 맞춘 값 — WanVaceToVideo 내부에서
    control_video/reference_image를 "center" 크롭 후 리사이즈하므로, 종횡비가
    다르면 얼굴 프레이밍이 잘릴 수 있다(2026-10-24, nodes_wan.py 소스 확인).

    reference_strength가 바로 WanVaceToVideo의 "strength" 입력 — 커뮤니티 가이드
    (arca.live, 2026-10-24 확인)가 "낮은 유사도" 문제의 해법으로 꼽은 그 파라미터.
    **단, strength는 control/reference 전체에 걸리는 단일 값이라 이것만으로는
    "control이 reference를 압도" 문제를 못 고친다는 게 Comfy Cloud 진단(10/26)
    으로 확정됨 — control_masks(2026-10-27 추가, mask_pass_dir)로 피사체 실루엣
    영역의 control을 꺼서 그 영역만 reference가 지배하게 하는 쪽으로 보완.

    mask_pass_dir: apply_camera_path.py가 함께 렌더하는 control_masks 시퀀스
    경로(피사체=0/비활성, 배경=1/활성 — 공식 노드 소스 기준 의미). None이면
    기존처럼 control_masks를 안 넘김(= 전체 활성, 기존 동작과 동일).
    """
    workflow = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": diffusion_model_name, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "wan", "device": "default"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": positive_prompt, "clip": ["2", 0]},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt, "clip": ["2", 0]},
        },
        "6": {
            # Wan 계열은 flow-shift 샘플링 보정이 필요 — 14B/1.3B 공식 템플릿 기본값 그대로
            "class_type": "ModelSamplingSD3",
            "inputs": {"model": ["1", 0], "shift": model_shift},
        },
        "7": {
            # 피사체 참조 이미지 — rembg로 흰 배경 전처리된 버전을 넘기는 걸 전제.
            # ComfyUI의 LoadImage는 자기 input/ 폴더 기준 "파일명"만 받는다(절대경로
            # 주면 400 Invalid image file — 2026-10-24 demo_bullet_time 1차 실행에서
            # 실측, docs: 이 함수가 받는 subject_image_path는 /content/... 절대경로일
            # 수도 있으므로 항상 basename만 추출해서 넘긴다.
            "class_type": "LoadImage",
            "inputs": {"image": os.path.basename(subject_image_path)},
        },
        "8": {
            # Blender depth 시퀀스 — VHS_LoadImagesPath가 이미지 배치로 로드
            "class_type": "VHS_LoadImagesPath",
            "inputs": {
                "directory": depth_pass_dir,
                "image_load_cap": frame_count,
                "skip_first_images": 0,
            },
        },
        "9": {
            "class_type": "WanVaceToVideo",
            "inputs": {
                "positive": ["4", 0],
                "negative": ["5", 0],
                "vae": ["3", 0],
                "control_video": ["8", 0],
                "reference_image": ["7", 0],
                "width": width,
                "height": height,
                "length": frame_count,
                "batch_size": 1,
                "strength": reference_strength,
            },
        },
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["6", 0],
                "positive": ["9", 0],
                "negative": ["9", 1],
                "latent_image": ["9", 2],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": 1.0,
            },
        },
        "11": {
            # WanVaceToVideo의 trim_latent 출력(참조이미지가 섞여 늘어난 latent 프레임을
            # 샘플링 후 제거) — 그대로 안 하면 출력 영상 맨 앞에 참조이미지 프레임이 낀다.
            "class_type": "TrimVideoLatent",
            "inputs": {"samples": ["10", 0], "trim_amount": ["9", 3]},
        },
        "12": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["11", 0], "vae": ["3", 0]},
        },
        "13": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["12", 0],
                "frame_rate": fps,
                "filename_prefix": f"morph_{shot_id}",
                "format": "video/h264-mp4",
                "pingpong": False,
                "save_output": True,
                "loop_count": 0,
            },
        },
    }

    if mask_pass_dir:
        workflow["14"] = {
            # control_masks 시퀀스 로드 — apply_camera_path.py가 depth/normal과
            # 같은 프레임 수로 함께 렌더해둔 것(피사체=검정/비활성, 배경=흰색/활성).
            "class_type": "VHS_LoadImagesPath",
            "inputs": {
                "directory": mask_pass_dir,
                "image_load_cap": frame_count,
                "skip_first_images": 0,
            },
        }
        workflow["15"] = {
            # WanVaceToVideo의 control_masks는 MASK 타입을 받음 — 로드된 흑백
            # PNG(IMAGE)를 red 채널 기준으로 MASK로 변환(그레이스케일이라 채널
            # 무관하게 값 동일).
            "class_type": "ImageToMask",
            "inputs": {"image": ["14", 0], "channel": "red"},
        }
        workflow["9"]["inputs"]["control_masks"] = ["15", 0]

    return workflow


def estimate_depth_norm(image_path: str):
    """subject 이미지의 상대깊이 맵(0~1, 높을수록 카메라에 가까움)을 추정.

    2026-11-28 확정 — Wan-Move 논문(arxiv 2512.08765) Sec.5.4/10.2를 직접 확인한
    결과, 카메라 오빗/카메라 제어는 모노큘러 depth로 전체 화면 포인트를 들어올려
    카메라 경로를 따라 재투영하는 방식이 공식 기법("drag background elements
    directly" / Geng et al. depth reprojection)이다 — 피사체 주변 점들이 원을
    그리며 도는 이전 방식(generate_orbit_track_coords, 2연속 실패)과는 다르다.
    여기선 전체 3D 재투영 대신 depth 상대값으로 시차(parallax) 크기만 조절하는
    경량 근사(generate_camera_parallax_track_coords 참고)를 쓴다 — 로컬 CPU에서
    Depth-Anything-V2-Small(~100MB, `pip install transformers`)이면 충분하다.
    """
    import numpy as np
    from PIL import Image
    from transformers import pipeline

    img = Image.open(image_path).convert("RGB")
    depth_pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
    result = depth_pipe(img)
    depth = np.array(result["depth"], dtype=np.float32)
    return (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)


def generate_camera_parallax_track_coords(
    depth_norm,
    num_frames: int,
    grid_cols: int = 12,
    grid_rows: int = 8,
    margin_frac: float = 0.04,
    arc_amplitude_frac: float = 0.2,
    vertical_amplitude_frac: float = 0.0,
) -> str:
    """depth_norm(estimate_depth_norm 출력)으로 "카메라가 피사체를 중심에 고정한 채
    좌우로 호를 그리며 도는" 시차 기반 포인트트랙 JSON(WanMoveTracksFromCoords용)을 생성.

    2026-11-28 핵심 교정: generate_orbit_track_coords(화면 전체가 같은 원을 그리며
    회전)는 논문이 설명하는 방식과 달랐고, 2연속 실패(고개회전 / 링 모양 소품 출현)로
    이어졌음이 논문 재확인으로 드러남. 논문 Sec.5.4의 "배경을 직접 드래그" 원리를
    깊이차 기반으로 근사:
        motion(point) = amplitude * (depth_norm[point] - subject_depth) * profile(t)
    피사체(depth ≈ subject_depth)는 거의 안 움직이고(카메라가 피사체를 주시하며
    돈다고 가정), 배경(더 멂=depth 작음)은 한쪽으로, 전경(더 가까움=depth 큼, 예:
    소파·오토만)은 반대쪽으로 움직여 실제 시차를 만든다. profile(t)는 -arc/2~+arc/2를
    왕복하는 완만한 S자(ease-in-out) 호 — 풀 360도 랩어라운드는 점이 화면 밖으로
    나갔다 들어오는 걸 포인트트랙 방식 자체가 표현 못 해서(논문에도 오빗 예시가 없고
    dolly-in/out·lateral 예시만 있는 이유가 이것) 의도적으로 뺐다.
    """
    import math

    h, w = depth_norm.shape
    margin_x = int(w * margin_frac)
    margin_y = int(h * margin_frac)
    xs = [margin_x + i * (w - 2 * margin_x) / max(1, grid_cols - 1) for i in range(grid_cols)]
    ys = [margin_y + j * (h - 2 * margin_y) / max(1, grid_rows - 1) for j in range(grid_rows)]

    cy, cx = h // 2, w // 2
    patch = depth_norm[max(0, cy - 20):cy + 20, max(0, cx - 20):cx + 20]
    subject_depth = float(patch.mean()) if patch.size else 0.5

    amplitude_px = arc_amplitude_frac * w
    vertical_px = vertical_amplitude_frac * h

    tracks: list[list[dict[str, float]]] = []
    for gy in ys:
        for gx in xs:
            px = min(w - 1, max(0, int(round(gx))))
            py = min(h - 1, max(0, int(round(gy))))
            rel = float(depth_norm[py, px]) - subject_depth
            frames = []
            for f in range(num_frames):
                t = f / max(1, num_frames - 1)
                # 2026-11-28 1차 실측 실패 교정: profile(0)이 0이 아니면(예: 이전의
                # sin(pi*(t-0.5))는 t=0에서 이미 -1) 0번째 프레임 트랙 좌표가 실제
                # start_image 내용과 어긋나 모델이 조건 자체를 무시하고 완전 정지
                # 화면을 내놓는다(1차 시도 실측: 배경·피사체 전부 고정, 패럴랙스 0).
                # ease-in-out이되 반드시 profile(0)=0에서 시작하는 단조증가 곡선으로 교체.
                profile = (1 - math.cos(math.pi * t)) / 2  # 0 -> ... -> 1, 단조증가
                dx = amplitude_px * rel * profile
                dy = vertical_px * rel * profile
                x = (px + dx) / w
                y = (py + dy) / h
                frames.append({
                    "x": round(min(1.0, max(0.0, x)), 4),
                    "y": round(min(1.0, max(0.0, y)), 4),
                })
            tracks.append(frames)
    return json.dumps(tracks)


def generate_dolly_track_coords(
    depth_norm,
    num_frames: int,
    grid_cols: int = 36,
    grid_rows: int = 20,
    margin_frac: float = 0.04,
    amplitude_frac: float = 0.2,
) -> str:
    """depth_norm으로 "카메라가 피사체 쪽으로 미는(dolly-in)" 단순한 포인트트랙 JSON을 생성.

    2026-11-28/29 세션: generate_camera_parallax_track_coords(피사체 기준 상대깊이차로
    배경/전경을 반대방향으로 미는 "오빗" 근사)를 96개·720개 트랙으로 3번 시도했지만
    전부 완전정지화면으로 실패(트랙 좌표 자체·밀도 모두 검증됐는데도). 논문이 실제
    성공 예시로 보여준 건 dolly-in/dolly-out/lateral처럼 더 단순한 카메라 이동뿐이라,
    "depth 기반 근사 자체가 이 모델에 안 먹히는가" vs "오빗이 유독 안 되는가"를
    분리해서 진단하기 위해 가장 단순한 형태(dolly-in)로 한 번 더 테스트한다.

    수식은 오빗 버전처럼 "피사체 기준 상대깊이차"가 아니라, 화면 중심에서 바깥쪽으로
    향하는 방향 × depth_norm(절대값, 가까울수록 큼) — 진짜 전진 돌리 카메라에서
    가까운 점일수록 화면 중심에서 더 빠르게 멀어져 보이는 것과 같은 부호/형태.
    화면 정중앙은 radial_dir=0이라 움직임이 없고(초점확장점), 가장자리+가까운
    점일수록 가장 많이 움직인다.
    """
    import math

    h, w = depth_norm.shape
    margin_x = int(w * margin_frac)
    margin_y = int(h * margin_frac)
    xs = [margin_x + i * (w - 2 * margin_x) / max(1, grid_cols - 1) for i in range(grid_cols)]
    ys = [margin_y + j * (h - 2 * margin_y) / max(1, grid_rows - 1) for j in range(grid_rows)]

    cx, cy = w / 2.0, h / 2.0
    amplitude_px = amplitude_frac * w

    tracks: list[list[dict[str, float]]] = []
    for gy in ys:
        for gx in xs:
            px = min(w - 1, max(0, int(round(gx))))
            py = min(h - 1, max(0, int(round(gy))))
            rdx, rdy = (px - cx), (py - cy)
            rlen = math.hypot(rdx, rdy) or 1.0
            ux, uy = rdx / rlen, rdy / rlen
            closeness = float(depth_norm[py, px])
            frames = []
            for f in range(num_frames):
                t = f / max(1, num_frames - 1)
                profile = (1 - math.cos(math.pi * t)) / 2  # 0 -> 1 단조증가, t=0에서 0 보장
                mag = amplitude_px * closeness * profile
                x = (px + ux * mag) / w
                y = (py + uy * mag) / h
                frames.append({
                    "x": round(min(1.0, max(0.0, x)), 4),
                    "y": round(min(1.0, max(0.0, y)), 4),
                })
            tracks.append(frames)
    return json.dumps(tracks)


def generate_orbit_track_coords(
    # 2026-11-28: 2연속 실패 확정(고개회전 / 링 모양 소품 출현) — 논문 재확인 결과
    # 화면 전체가 "같은 원"을 그리며 도는 이 방식 자체가 틀렸었다. 위
    # generate_camera_parallax_track_coords로 교체됨. 이 함수는 참고용으로만 보존.
    num_frames: int,
    num_tracks: int = 5,
    arc_degrees: float = 360.0,
    start_phase_deg: float = 0.0,
    clockwise: bool = True,
    center_x: float = 0.5,
    center_y: float = 0.5,
    radius_x: float = 0.22,
    radius_y: float = 0.12,
    track_spread: float = 0.025,
) -> str:
    """WanMoveTracksFromCoords.track_coords용 원형 오빗 2D 포인트트랙 JSON 생성.

    WanMoveTrackToVideo는 3D 카메라 외부 파라미터가 아니라 화면 좌표계(0~1 정규화)
    위의 2D 포인트 궤적만 입력으로 받는다. "카메라가 피사체 주위를 도는" 느낌을
    내려면, 화면 중심 근처의 포인트 묶음이 전부 같은 각속도로 타원을 그리며 함께
    회전하게 만들어 회전 시차(parallax)처럼 보이게 하는 방식을 쓴다 — 단일 직선
    이동(GenerateTracks 기본값)과 달리 포인트마다 위상(phase_offset)과 반경 지터
    (track_spread)만 다르고 궤도 자체는 공유한다.

    radius_y를 radius_x보다 작게 둔 건 수평에 가까운 시점에서 원형 경로가 타원으로
    투영되는 걸 흉내낸 것(진짜 원이면 카메라가 피사체를 수직으로 내려다보는 셈이 됨).
    arc_degrees=360이면 한 바퀴를 꽉 채우고, 180 등으로 줄이면 bullet-time처럼 반바퀴만 돈다.
    """
    direction = 1 if clockwise else -1
    tracks: list[list[dict[str, float]]] = []
    for k in range(num_tracks):
        phase_offset = math.radians(360.0 * k / num_tracks) if num_tracks > 1 else 0.0
        # num_tracks개 포인트가 다 똑같은 반경이면 "하나의 점"처럼 보이기 쉬워
        # 트랙마다 반경을 track_spread만큼 살짝 벌려 point-cloud가 함께 도는
        # 것처럼 보이게 한다(기존 GenerateTracks 폴백의 track_spread와 동일 의도).
        radius_scale = 1.0 + (k - (num_tracks - 1) / 2) * track_spread
        frames = []
        for f in range(num_frames):
            t = f / max(1, num_frames - 1)
            angle = (
                math.radians(start_phase_deg)
                + direction * math.radians(arc_degrees) * t
                + phase_offset
            )
            x = center_x + radius_x * radius_scale * math.cos(angle)
            y = center_y + radius_y * radius_scale * math.sin(angle)
            frames.append({"x": round(x, 4), "y": round(y, 4)})
        tracks.append(frames)
    return json.dumps(tracks)


def build_workflow_wanmove_gguf(
    shot_id: str,
    subject_image_path: str,
    positive_prompt: str,
    negative_prompt: str = "blurry, distorted anatomy, extra limbs, low quality, static, no motion",
    fps: int = 16,
    width: int = 832,
    height: int = 480,
    length: int = 81,
    track_coords: str | None = None,
    track_strength: float = 1.0,
    unet_name: str = "Wan-Move-14B-480P-Q4_K_M.gguf",
    clip_name: str = "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    vae_name: str = "wan_2.1_vae.safetensors",
    clip_vision_name: str = "clip_vision_h.safetensors",
    lora_name: str = "Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors",
    lora_strength: float = 1.0,
    steps: int = 6,
    cfg: float = 1.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    seed: int = 0,
) -> dict:
    """Wan-Move(GGUF Q4_K_M, 무료 Colab T4 대상) 백엔드 ComfyUI API 포맷 워크플로우.

    2026-10-30, ComfyUI 코어 소스(comfy_extras/nodes_wanmove.py, comfy_extras/
    custom_nodes/ComfyUI-GGUF/nodes.py)를 직접 읽어 확정한 스키마 — 추측 아님.
    Wan-Move 전용 노드 5개(WanMoveTrackToVideo/WanMoveTracksFromCoords/
    WanMoveConcatTrack/WanMoveVisualizeTracks/GenerateTracks)는 ComfyUI 코어에
    기본 내장돼 있어 커스텀 노드팩이 필요 없다(city96/ComfyUI-GGUF 로더만 추가 설치).

    track_coords를 안 주면(None) GenerateTracks로 단순 좌→우 이동 궤적을 생성해
    "배관(plumbing)이 끝까지 도는지"부터 검증하는 용도로 쓴다 — 진짜 카메라 오빗
    궤적을 쓰려면 track_coords에 트랙별 프레임 {"x":..,"y":..} 리스트의 JSON
    문자열을 직접 넘길 것(WanMoveTracksFromCoords.track_coords 포맷).

    WanMoveTrackToVideo.start_image는 **필수**(소스상 optional 아님) — VACE의
    reference_image와 달리 흰 배경 전처리 불필요, 원본 참조사진 그대로 사용.
    lightx2v cfg-step-distill LoRA를 모델에 적용해 steps=6/cfg=1.0 같은 저스텝
    조합을 쓰는 게 전제(LoRA 없이 일반 steps/cfg로도 돌아가지만 훨씬 느림).
    """
    workflow = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": unet_name}},
        "2": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": lora_name, "strength_model": lora_strength},
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "wan", "device": "default"},
        },
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "5": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": clip_vision_name}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": positive_prompt, "clip": ["3", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["3", 0]}},
        "8": {
            "class_type": "LoadImage",
            "inputs": {"image": os.path.basename(subject_image_path)},
        },
        "9": {
            "class_type": "CLIPVisionEncode",
            "inputs": {"clip_vision": ["5", 0], "image": ["8", 0], "crop": "center"},
        },
        "11": {
            "class_type": "WanMoveTrackToVideo",
            "inputs": {
                "positive": ["6", 0],
                "negative": ["7", 0],
                "vae": ["4", 0],
                "tracks": ["10", 0],
                "strength": track_strength,
                "width": width,
                "height": height,
                "length": length,
                "batch_size": 1,
                "start_image": ["8", 0],
                "clip_vision_output": ["9", 0],
            },
        },
        "12": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2", 0],
                "positive": ["11", 0],
                "negative": ["11", 1],
                "latent_image": ["11", 2],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": 1.0,
            },
        },
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["4", 0]}},
        "14": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["13", 0],
                "frame_rate": fps,
                "filename_prefix": f"morph_{shot_id}_wanmove",
                "format": "video/h264-mp4",
                "pingpong": False,
                "save_output": True,
                "loop_count": 0,
            },
        },
    }

    if track_coords:
        workflow["10"] = {
            "class_type": "WanMoveTracksFromCoords",
            "inputs": {"track_coords": track_coords},
        }
    else:
        # 좌→우 단순 이동 궤적 — 실제 오빗 의미론 검증 전, 파이프라인 배관 자체의
        # 동작 여부(로드/샘플링/디코드/인코딩까지 에러 없이 도는지)를 먼저 확인하는 용도.
        workflow["10"] = {
            "class_type": "GenerateTracks",
            "inputs": {
                "width": width,
                "height": height,
                "start_x": 0.3,
                "start_y": 0.5,
                "mid_x": 0.5,
                "mid_y": 0.5,
                "end_x": 0.7,
                "end_y": 0.5,
                "num_frames": length,
                "num_tracks": 5,
                "track_spread": 0.025,
                "bezier": False,
                "interpolation": "linear",
            },
        }

    return workflow


def write_workflow_json(out_path: str, backend: str = "sd15_animatediff", **kwargs) -> None:
    if backend == "wan_vace":
        wf = build_workflow_vace(**kwargs)
    elif backend == "wanmove_gguf":
        wf = build_workflow_wanmove_gguf(**kwargs)
    else:
        wf = build_workflow(**kwargs)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(wf, f, indent=2, ensure_ascii=False)
    print(f"워크플로우 저장({backend}): {out_path} ({len(wf)} nodes)")


if __name__ == "__main__":
    # 데모 1개 샷으로 템플릿 생성 — Colab에서 노드팩/모델 설치 후 이 파일을 그대로
    # /prompt 로 POST해서 1차 동작 검증하는 용도.
    here = os.path.dirname(__file__)
    write_workflow_json(
        os.path.join(here, "workflows", "bullet_time_morph_vace.json"),
        backend="wan_vace",
        shot_id="demo_bullet_time",
        depth_pass_dir="/content/render/demo_bullet_time/depth",
        subject_image_path="subject_ref_clean.png",
        positive_prompt="cinematic photoreal subject, bullet time orbit shot, consistent identity",
    )
    write_workflow_json(
        os.path.join(here, "workflows", "bullet_time_morph_sd15_legacy.json"),
        backend="sd15_animatediff",
        shot_id="demo_bullet_time",
        depth_pass_dir="/content/render/demo_bullet_time/depth",
        subject_image_path="subject_ref.png",
        positive_prompt="cinematic photoreal subject, bullet time orbit shot, consistent identity",
    )
    # Wan-Move 백엔드 2026-11-28 재설계: "화면 전체가 같은 원을 그리며 도는" 방식은
    # 2연속 실패(고개회전 / 링 모양 소품 출현)가 확정됐고, 논문 재확인 결과 원인도
    # 밝혀졌다(generate_orbit_track_coords 독스트링 참고) — depth 기반 시차 방식
    # (generate_camera_parallax_track_coords)으로 교체. 참조 이미지도 흰 배경
    # (subject_ref.png)으로는 애초에 "배경 시차"가 생길 수 없어서, 배경이 있는
    # 사진(그랜드 볼룸 세트, comfyui/assets/subject_ref_ballroom.png)으로 교체.
    ballroom_image = os.path.join(here, "assets", "subject_ref_ballroom.png")
    depth_norm = estimate_depth_norm(ballroom_image)
    # 2026-11-28 2차 실측 실패 교정: 96개 트랙으론 패럴랙스가 전혀 반영 안 됐다(완전
    # 정지화면, 트랙 좌표 자체 검증 결과 최대 78px 이동은 정상 계산됐었음). 논문
    # 실측(Table 6-7)이 카메라 제어엔 512~1024개 트랙이 필요하다고 명시한 걸 뒤늦게
    # 반영 — 36x20=720개로 밀도를 대폭 올림.
    parallax_track_coords = generate_camera_parallax_track_coords(
        depth_norm, num_frames=81, grid_cols=36, grid_rows=20
    )
    write_workflow_json(
        os.path.join(here, "workflows", "demo_camera_parallax_arc_wanmove.json"),
        backend="wanmove_gguf",
        shot_id="demo_camera_parallax_arc",
        subject_image_path="subject_ref_ballroom.png",
        positive_prompt=(
            "cinematic photoreal woman in sparkling gown sitting in a grand ballroom, "
            "warm chandelier light, camera slowly arcs side to side, background parallax motion, "
            "subject stays centered and still, consistent identity"
        ),
        track_coords=parallax_track_coords,
    )
    # 2026-11-29: 오빗 근사가 3번(96개/720개 등) 전부 완전정지화면으로 실패해서,
    # "depth 기반 근사 자체가 안 먹히는가" vs "오빗이 유독 안 되는가"를 분리 진단하기
    # 위해 논문이 실제 성공사례로 보여준 가장 단순한 카메라이동(dolly-in)으로 테스트.
    dolly_track_coords = generate_dolly_track_coords(depth_norm, num_frames=81, grid_cols=36, grid_rows=20)
    write_workflow_json(
        os.path.join(here, "workflows", "demo_camera_dolly_in_wanmove.json"),
        backend="wanmove_gguf",
        shot_id="demo_camera_dolly_in",
        subject_image_path="subject_ref_ballroom.png",
        positive_prompt=(
            "cinematic photoreal woman in sparkling gown sitting in a grand ballroom, "
            "warm chandelier light, camera slowly pushes in toward the subject, consistent identity"
        ),
        track_coords=dolly_track_coords,
    )
