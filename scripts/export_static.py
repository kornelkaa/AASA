"""Precompute every scene/frame result and write a static site for Cloudflare Pages.

Output layout (default: site/):
    index.html                      static/index.html with static mode switched on
    data/scenes.json                same shape as GET /scenes
    data/frames/<scene>/<frame>.jpg same bytes as GET /frame
    data/analysis/<scene>/<frame>.json  same shape as POST /analyze

The export is resumable: frames whose analysis JSON already exists are skipped,
so a run interrupted by Groq rate limits can simply be restarted.

Usage:
    python scripts/export_static.py                 # all scenes
    python scripts/export_static.py --scenes 0 1    # only some scenes
    python scripts/export_static.py --force         # recompute everything
"""

import argparse
import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from nuscenes.nuscenes import NuScenes  # noqa: E402

from aasa.agent import AutonomousSceneAgent  # noqa: E402
from aasa.dataset import NuScenesDataset  # noqa: E402
from aasa.detector import SceneDetector  # noqa: E402
from aasa.fusion import calculate_distances  # noqa: E402

STATIC_FLAG = "<script>window.AASA_STATIC = true;</script>"


def analyze_with_retry(agent, fusion_results, attempts=5):
    for attempt in range(attempts):
        try:
            return agent.analyze_scene(fusion_results)
        except Exception as exc:  # Groq rate limits / transient errors
            wait = 2 ** attempt * 5
            print(f"    agent error ({exc}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("LLM agent failed after retries")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(BASE_DIR / "site"), help="output directory")
    parser.add_argument("--dataroot", default=str(BASE_DIR / "data" / "nuscenes"))
    parser.add_argument("--scenes", type=int, nargs="*", help="scene indexes to export (default: all)")
    parser.add_argument("--force", action="store_true", help="recompute analyses that already exist")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to sleep between LLM calls")
    args = parser.parse_args()

    out = Path(args.out)
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    nusc = NuScenes(version="v1.0-mini", dataroot=args.dataroot, verbose=False)
    detector = SceneDetector()
    agent = AutonomousSceneAgent()

    # index.html with the static flag injected before the app script
    html = (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")
    html = html.replace("<script>", STATIC_FLAG + "\n  <script>", 1)
    (out / "index.html").write_text(html, encoding="utf-8")

    scenes = [
        {
            "index": i,
            "name": scene["name"],
            "description": scene["description"],
            "frames": scene["nbr_samples"],
        }
        for i, scene in enumerate(nusc.scene)
    ]
    (data_dir / "scenes.json").write_text(json.dumps(scenes, indent=2), encoding="utf-8")

    scene_indexes = args.scenes if args.scenes else range(len(nusc.scene))
    for scene in scene_indexes:
        dataset = NuScenesDataset(nusc, scene_index=scene)
        frames_dir = data_dir / "frames" / str(scene)
        analysis_dir = data_dir / "analysis" / str(scene)
        frames_dir.mkdir(parents=True, exist_ok=True)
        analysis_dir.mkdir(parents=True, exist_ok=True)

        for frame in range(len(dataset)):
            image_path = frames_dir / f"{frame}.jpg"
            analysis_path = analysis_dir / f"{frame}.json"
            image = dataset[frame]

            if not image_path.exists() or args.force:
                image.save(image_path, format="JPEG")

            if analysis_path.exists() and not args.force:
                continue

            print(f"scene {scene} frame {frame}/{len(dataset) - 1}")
            detections = detector.detect(image)
            fusion_results = calculate_distances(nusc, dataset.sample_tokens[frame], detections)
            decision = analyze_with_retry(agent, fusion_results)

            result = {"scene": scene, "frame": frame, "detections": fusion_results, "decision": decision}
            analysis_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            if args.delay:
                time.sleep(args.delay)

    print(f"Static site written to {out}")


if __name__ == "__main__":
    main()
