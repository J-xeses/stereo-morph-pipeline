"""
Wan-Move 카메라 패럴랙스 데모 샷을 이미 떠있는 ComfyUI 서버에 제출하는 원샷 스크립트.

전제: bootstrap_wanmove_and_tunnel.py로 ComfyUI가 이미 127.0.0.1:8188에서 돌고 있을 것.

2026-11-28: 참조 이미지가 이제 repo에 커밋돼 있어(comfyui/assets/subject_ref_ballroom.png)
수동 업로드가 필요 없다 — 셀 0(레포 클론)만 하면 이 스크립트가 바로 복사해서 쓴다.

Colab에서 쓰는 법:
    !python /content/stereo-morph-pipeline/colab/submit_wanmove_demo.py
"""
from __future__ import annotations

import json
import shutil

import requests

SUBJECT_SRC = "/content/stereo-morph-pipeline/comfyui/assets/subject_ref_ballroom.png"
SUBJECT_DST = "/content/ComfyUI/input/subject_ref_ballroom.png"
WORKFLOW_PATH = (
    "/content/stereo-morph-pipeline/comfyui/workflows/demo_camera_parallax_arc_wanmove.json"
)

shutil.copy(SUBJECT_SRC, SUBJECT_DST)
print(f"참조 이미지 복사 완료: {SUBJECT_DST}")

with open(WORKFLOW_PATH, encoding="utf-8") as f:
    workflow = json.load(f)

resp = requests.post("http://127.0.0.1:8188/prompt", json={"prompt": workflow})
print(resp.status_code, resp.text[:1000])
