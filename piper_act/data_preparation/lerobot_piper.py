#!/usr/bin/env python3
"""
Convert Piper HDF5 episodes to LeRobotDataset v3 video format.

适配你的松灵 / Pika 数据：
1. 只读取 camera/color/pikaGripperDepthCamera，不读取 fisheye。
2. observation.state = arm/jointStatePosition/master[t]
3. action = arm/jointStatePosition/master[t + 1]
4. 支持 BGR -> RGB 修正：默认 --image-color-order bgr。
5. 默认生成官方推荐的 videos/*.mp4 结构：
   - 先生成临时 image/parquet 数据集：<root>_tmp_image
   - 再调用 lerobot-edit-dataset --operation.type convert_to_video
   - 最终输出到 --root
6. 自动修复 meta/stats.json，补充 observation.images.front 的 ImageNet 统计量，
   避免训练 ACT 时 KeyError: 'observation.images.front'。
    python ~/piper_lerobot_tools/lerobot_piper_video.py   --src /file_system/nas/algorithm/chenming.zhang/datasets/test/hdf5   --root /file_system/nas/algorithm/chenming.zhang/datasets/act_test_video   --repo-id wanyouwanxiang/pika_test_datas   --fps 30   --task "pick up the object"   --overwrite
"""

import argparse
import inspect
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
from tqdm import tqdm

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except Exception:
    from lerobot.datasets import LeRobotDataset


IMAGE_KEY = "camera/color/pikaGripperDepthCamera"
JOINT_KEY = "arm/jointStatePosition/master"
IMAGE_FEATURE = "observation.images.front"
STATE_FEATURE = "observation.state"
ACTION_FEATURE = "action"


IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],
    "std": [[[0.229]], [[0.224]], [[0.225]]],
    "min": [[[0.0]], [[0.0]], [[0.0]]],
    "max": [[[1.0]], [[1.0]], [[1.0]]],
}


def read_instruction(h5_file) -> str:
    if "instruction" not in h5_file:
        return "pick up the object"

    raw = h5_file["instruction"][()]

    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="ignore")
    elif isinstance(raw, str):
        text = raw
    elif hasattr(raw, "decode"):
        text = raw.decode("utf-8", errors="ignore")
    else:
        text = str(raw)

    text = text.strip()
    return text if text else "pick up the object"


def find_hdf5_files(src: Path) -> List[Path]:
    files = sorted(src.glob("*.hdf5")) + sorted(src.glob("*.h5"))
    if not files:
        raise FileNotFoundError(f"没有在 {src} 找到 .hdf5 或 .h5 文件")
    return files


def find_mp4_files(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return sorted(root.rglob("*.mp4"))


def normalize_image(image, image_color_order: str) -> np.ndarray:
    """
    LeRobot/PIL 按 RGB 解释 HWC uint8 数组。
    你的 HDF5 已验证是 BGR，所以默认 BGR -> RGB。
    """
    image = np.asarray(image)

    if image.ndim != 3:
        raise ValueError(f"图像应为 HWC 三维数组，但得到 shape={image.shape}")

    if image.shape[-1] == 4:
        image = image[..., :3]

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    else:
        image = image.copy()

    if image_color_order == "bgr":
        image = image[..., ::-1].copy()
    elif image_color_order == "rgb":
        image = np.ascontiguousarray(image)
    else:
        raise ValueError(f"未知 image_color_order={image_color_order}，只能是 rgb 或 bgr")

    return image


def build_features(first_h5_path: Path) -> Dict:
    with h5py.File(first_h5_path, "r") as f:
        if IMAGE_KEY not in f:
            raise KeyError(f"第一个文件缺少图像字段: {IMAGE_KEY}")
        if JOINT_KEY not in f:
            raise KeyError(f"第一个文件缺少关节字段: {JOINT_KEY}")

        image_shape = f[IMAGE_KEY].shape[1:]  # e.g. (480, 640, 3)
        state_dim = f[JOINT_KEY].shape[1]     # e.g. 7

    h, w, c = image_shape

    if state_dim == 7:
        dim_names = [
            "joint_1",
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
            "gripper",
        ]
    else:
        dim_names = [f"joint_{i + 1}" for i in range(state_dim)]

    # 只定义一个相机，不定义 fisheye。
    return {
        IMAGE_FEATURE: {
            "dtype": "image",
            "shape": (h, w, c),
            "names": ["height", "width", "channel"],
        },
        STATE_FEATURE: {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": dim_names,
        },
        ACTION_FEATURE: {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": dim_names,
        },
    }


def create_dataset(repo_id: str, root: Path, fps: int, features: Dict):
    """
    不同 LeRobot 版本 create 参数不完全一致。
    用 inspect 只传当前版本支持的参数。
    """
    candidate_kwargs = {
        "repo_id": repo_id,
        "root": root,
        "fps": fps,
        "robot_type": "piper",
        "features": features,
        "use_videos": True,
        "streaming_encoding": True,
    }

    sig = inspect.signature(LeRobotDataset.create)
    supported = set(sig.parameters.keys())
    kwargs = {k: v for k, v in candidate_kwargs.items() if k in supported}

    print("[INFO] LeRobotDataset.create 参数:")
    for k, v in kwargs.items():
        if k == "features":
            print(f"  {k}: {list(v.keys())}")
        else:
            print(f"  {k}: {v}")

    return LeRobotDataset.create(**kwargs)


def write_lerobot_dataset(
    src: Path,
    work_root: Path,
    repo_id: str,
    fps: int,
    task_arg: str,
    image_color_order: str,
) -> Tuple[int, int]:
    h5_files = find_hdf5_files(src)
    features = build_features(h5_files[0])

    dataset = create_dataset(
        repo_id=repo_id,
        root=work_root,
        fps=fps,
        features=features,
    )

    good_eps = 0
    skip_eps = 0

    for h5_path in tqdm(h5_files, desc="Converting HDF5"):
        with h5py.File(h5_path, "r") as f:
            if IMAGE_KEY not in f:
                print(f"[WARN] 跳过 {h5_path.name}: 缺少 {IMAGE_KEY}")
                skip_eps += 1
                continue

            if JOINT_KEY not in f:
                print(f"[WARN] 跳过 {h5_path.name}: 缺少 {JOINT_KEY}")
                skip_eps += 1
                continue

            images = f[IMAGE_KEY]
            states = np.asarray(f[JOINT_KEY][:], dtype=np.float32)

            n = min(len(images), len(states))
            n = n - 1  # action[t] = state[t + 1]

            if n < 2:
                print(f"[WARN] 跳过 {h5_path.name}: 有效帧太少 n={n}")
                skip_eps += 1
                continue

            if not np.isfinite(states[: n + 1]).all():
                print(f"[WARN] 跳过 {h5_path.name}: joint state 里面有 NaN 或 Inf")
                skip_eps += 1
                continue

            task = task_arg.strip() if task_arg.strip() else read_instruction(f)

            for t in range(n):
                image = normalize_image(images[t], image_color_order=image_color_order)
                state = states[t].astype(np.float32)
                action = states[t + 1].astype(np.float32)

                frame = {
                    IMAGE_FEATURE: image,
                    STATE_FEATURE: state,
                    ACTION_FEATURE: action,
                    "task": task,
                }

                dataset.add_frame(frame)

            dataset.save_episode()
            good_eps += 1

    dataset.finalize()

    print("\n[DONE] 临时数据集写入完成")
    print(f"临时保存位置: {work_root}")
    print(f"成功 episode: {good_eps}")
    print(f"跳过 episode: {skip_eps}")

    return good_eps, skip_eps


def run_command(cmd: List[str]) -> bool:
    print("\n[CMD]", " ".join(str(x) for x in cmd))
    proc = subprocess.run(
        [str(x) for x in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(proc.stdout)
    return proc.returncode == 0


def convert_image_dataset_to_video(work_root: Path, final_root: Path, repo_id: str, new_repo_id: str) -> bool:
    """
    使用 LeRobot 官方 CLI 把 image/parquet 版转换成 videos/mp4 版。
    你的版本支持的操作名是 convert_to_video。
    """
    if final_root.exists():
        shutil.rmtree(final_root)

    cmds = [
        [
            "lerobot-edit-dataset",
            "--repo_id", repo_id,
            "--root", str(work_root),
            "--new_repo_id", new_repo_id,
            "--operation.type", "convert_to_video",
            "--operation.output_dir", str(final_root),
        ],
        [
            "lerobot-edit-dataset",
            "--repo_id", str(work_root),
            "--new_repo_id", new_repo_id,
            "--operation.type", "convert_to_video",
            "--operation.output_dir", str(final_root),
        ],
        [
            "lerobot-edit-dataset",
            "--repo_id", repo_id,
            "--root", str(work_root),
            "--operation.type", "convert_to_video",
            "--operation.output_dir", str(final_root),
        ],
    ]

    for cmd in cmds:
        ok = run_command(cmd)
        if ok and find_mp4_files(final_root):
            return True

    return False


def patch_visual_stats(root: Path, image_feature: str = IMAGE_FEATURE) -> None:
    """
    修复 LeRobot 训练 ACT 时的 KeyError: observation.images.front。
    你的 train 配置默认 dataset.use_imagenet_stats=True，vision_backbone=resnet18，
    所以这里给视觉特征补 ImageNet mean/std。
    """
    stats_path = root / "meta" / "stats.json"
    info_path = root / "meta" / "info.json"

    if not stats_path.exists():
        raise FileNotFoundError(f"找不到 stats.json: {stats_path}")
    if not info_path.exists():
        raise FileNotFoundError(f"找不到 info.json: {info_path}")

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    features = info.get("features", {})

    if image_feature not in features:
        print(f"[WARN] info.json 里没有 {image_feature}，跳过图像 stats 修复。")
        return

    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    if image_feature not in stats:
        stats[image_feature] = IMAGENET_STATS
        action = "补充"
    else:
        # 保守覆盖，避免之前不完整只有部分字段。
        for k, v in IMAGENET_STATS.items():
            stats[image_feature][k] = v
        action = "更新"

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4)

    print(f"[INFO] 已{action} {stats_path} 里的 {image_feature} 图像统计量。")


def validate_dataset(root: Path) -> None:
    print("\n[CHECK] 输出目录:", root)
    print("[CHECK] 顶层文件:")
    if root.exists():
        for p in sorted(root.iterdir()):
            print(" ", p.name)

    mp4_files = find_mp4_files(root)
    print(f"[CHECK] mp4 文件数: {len(mp4_files)}")
    for p in mp4_files[:5]:
        print(" ", p)

    fisheye_hits = [p for p in root.rglob("*") if "fisheye" in str(p).lower()]
    print(f"[CHECK] fisheye 相关路径数: {len(fisheye_hits)}")
    for p in fisheye_hits[:5]:
        print(" ", p)

    stats_path = root / "meta" / "stats.json"
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        print("[CHECK] stats keys:")
        for k in stats.keys():
            print(" ", k)

    if not mp4_files:
        raise RuntimeError(
            "没有生成 mp4。当前 LeRobot 版本可能没有成功执行 video 转换。"
            "正式训练/上传建议先解决 mp4。"
        )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--src", type=str, default="/home/xiang/hdf5")
    parser.add_argument("--root", type=str, default="/home/xiang/lerobot_datasets/piper_act_demo")
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--new-repo-id", type=str, default="")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--push-to-hub", action="store_true")

    parser.add_argument(
        "--image-color-order",
        choices=["rgb", "bgr"],
        default="bgr",
        help="HDF5 图像原始通道顺序。你现在的数据已验证应使用 bgr。",
    )

    parser.add_argument(
        "--force-video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="默认开启。最终 --root 输出 videos/*.mp4 版本；中间数据写到 *_tmp_image。",
    )
    parser.add_argument("--keep-tmp", action="store_true")

    parser.add_argument(
        "--fix-image-stats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="默认开启。自动给 meta/stats.json 补 observation.images.front 的 ImageNet 统计量。",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    src = Path(args.src).expanduser()
    final_root = Path(args.root).expanduser()
    new_repo_id = args.new_repo_id.strip() or args.repo_id

    if args.force_video:
        work_root = final_root.parent / f"{final_root.name}_tmp_image"
    else:
        work_root = final_root

    if args.overwrite:
        if final_root.exists():
            shutil.rmtree(final_root)
        if work_root.exists() and work_root != final_root:
            shutil.rmtree(work_root)
    else:
        if final_root.exists():
            raise FileExistsError(f"{final_root} 已存在。如果要覆盖，请加 --overwrite")
        if work_root.exists() and work_root != final_root:
            raise FileExistsError(f"{work_root} 已存在。如果要覆盖，请加 --overwrite")

    write_lerobot_dataset(
        src=src,
        work_root=work_root,
        repo_id=args.repo_id,
        fps=args.fps,
        task_arg=args.task,
        image_color_order=args.image_color_order,
    )

    if not args.force_video:
        output_root = work_root
    else:
        direct_mp4 = find_mp4_files(work_root)
        if direct_mp4:
            print(f"\n[INFO] 临时数据集已经直接生成 mp4，共 {len(direct_mp4)} 个。")
            if final_root.exists():
                shutil.rmtree(final_root)
            shutil.move(str(work_root), str(final_root))
            output_root = final_root
        else:
            print("\n[WARN] LeRobotDataset.create 没有直接生成 mp4。")
            print("[INFO] 开始调用 lerobot-edit-dataset convert_to_video 生成官方 videos/*.mp4 版本。")

            ok = convert_image_dataset_to_video(
                work_root=work_root,
                final_root=final_root,
                repo_id=args.repo_id,
                new_repo_id=new_repo_id,
            )

            if not ok:
                print("\n[ERROR] 自动 convert_to_video 失败。")
                print(f"临时数据集保留在: {work_root}")
                print("你可以手动尝试:")
                print(
                    f"lerobot-edit-dataset --repo_id {args.repo_id} "
                    f"--root {work_root} "
                    f"--operation.type convert_to_video "
                    f"--operation.output_dir {final_root}"
                )
                raise SystemExit(1)

            output_root = final_root

            if not args.keep_tmp and work_root.exists():
                shutil.rmtree(work_root)

    if args.fix_image_stats:
        patch_visual_stats(output_root)

    validate_dataset(output_root)

    print("\n[DONE] 最终 LeRobotDataset 已生成")
    print(f"最终保存位置: {output_root}")
    print(f"repo_id: {new_repo_id}")
    print("注意：最终数据集应该包含 data/、meta/、videos/ 三个目录，并且 stats.json 应包含 observation.images.front。")

    if args.push_to_hub:
        print("\n[INFO] 开始上传到 Hugging Face Hub...")
        ds = LeRobotDataset(repo_id=new_repo_id, root=output_root)
        ds.push_to_hub()
        print("[DONE] 上传完成")


if __name__ == "__main__":
    main()
