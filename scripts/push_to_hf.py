#!/usr/bin/env python3
"""Upload merged Zorbe KYC checkpoints directly from Modal Volume to Hugging Face Hub.

Runs inside a lightweight CPU Modal container mounting ``kyc-take-home-vol`` so the
7.5 GiB (4B) and 4.1 GiB (2B) safetensors upload at datacenter bandwidth without
downloading to your laptop.

Usage:
    # Preview upload plan locally (no network or HF_TOKEN required)
    python3 scripts/push_to_hf.py --dry-run

    # Real upload (reads HF_TOKEN from env or --hf-token)
    python3 scripts/push_to_hf.py --namespace <your-hf-username-or-org>
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
VOLUME_NAME = "kyc-take-home-vol"
VOLUME_MOUNT = "/vol/kyc"


@dataclass(frozen=True)
class ModelExportSpec:
    slug: str
    volume_rel_dir: str
    model_card_path: Path
    default_repo_name: str
    license: str = "apache-2.0"

    @property
    def container_dir(self) -> str:
        return f"{VOLUME_MOUNT}/{self.volume_rel_dir.lstrip('/')}"


DEFAULT_EXPORTS: tuple[ModelExportSpec, ...] = (
    ModelExportSpec(
        slug="4b",
        volume_rel_dir="outputs/stage5_o2_cds_po_cctpo_4b/stage4_grpo_warm_start_rl/merged",
        model_card_path=REPO_ROOT / "docs/MODEL_CARDS/zorbe-kyc-o2-cds-po-cctpo-4b.md",
        default_repo_name="zorbe-kyc-o2-cds-po-cctpo-4b",
    ),
    ModelExportSpec(
        slug="2b",
        volume_rel_dir="outputs/stage5_o2_cds_po_cctpo_qwen35_2b/stage4_grpo_warm_start_rl/merged",
        model_card_path=REPO_ROOT / "docs/MODEL_CARDS/zorbe-kyc-o2-cds-po-cctpo-qwen35-2b.md",
        default_repo_name="zorbe-kyc-o2-cds-po-cctpo-qwen35-2b",
    ),
)


def _load_dotenv_token(env_path: Path) -> str:
    if not env_path.is_file():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("HF_TOKEN="):
            return stripped.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _build_plan(
    exports: list[ModelExportSpec],
    *,
    namespace: str,
    private: bool,
) -> dict[str, Any]:
    return {
        "volume_name": VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "namespace": namespace,
        "private": private,
        "models": [
            {
                "slug": spec.slug,
                "repo_id": f"{namespace}/{spec.default_repo_name}",
                "volume_path": spec.container_dir,
                "model_card_local": str(spec.model_card_path),
                "model_card_exists": spec.model_card_path.is_file(),
                "license": spec.license,
            }
            for spec in exports
        ],
    }


def _upload_from_modal(
    exports: list[ModelExportSpec],
    *,
    namespace: str,
    hf_token: str,
    private: bool,
) -> list[dict[str, Any]]:
    import modal  # type: ignore[import-not-found]

    image = modal.Image.debian_slim(python_version="3.13").pip_install(
        "huggingface_hub>=0.27",
        "hf_transfer>=0.1.9",
    )
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
    app = modal.App("kyc-hf-exporter", image=image)

    @app.function(volumes={VOLUME_MOUNT: vol}, timeout=1800, serialized=True)
    def push_one(
        repo_id: str,
        container_dir: str,
        readme_text: str,
        token: str,
        is_private: bool,
    ) -> dict[str, Any]:
        import os
        from pathlib import Path
        from huggingface_hub import HfApi

        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        vol.reload()
        src = Path(container_dir)
        if not src.is_dir():
            raise FileNotFoundError(f"Merged checkpoint not found on volume: {src}")

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=is_private, exist_ok=True)
        api.upload_folder(
            folder_path=str(src),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload merged Zorbe KYC adjudicator weights and tokenizer",
        )
        if readme_text:
            api.upload_file(
                path_or_fileobj=readme_text.encode("utf-8"),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="model",
                commit_message="Add model card README.md",
            )
        files = sorted(p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file())
        return {
            "repo_id": repo_id,
            "url": f"https://huggingface.co/{repo_id}",
            "uploaded_files": files,
            "private": is_private,
        }

    results: list[dict[str, Any]] = []
    with app.run():
        handles = []
        for spec in exports:
            repo_id = f"{namespace}/{spec.default_repo_name}"
            readme_text = (
                spec.model_card_path.read_text(encoding="utf-8")
                if spec.model_card_path.is_file()
                else ""
            )
            handles.append(
                push_one.spawn(repo_id, spec.container_dir, readme_text, hf_token, private)
            )
        for h in handles:
            results.append(h.get())
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--namespace",
        type=str,
        default="<hf-namespace>",
        help="Hugging Face user or org namespace (e.g. your-username).",
    )
    parser.add_argument(
        "--models",
        choices=("all", "4b", "2b"),
        default="all",
        help="Which checkpoint(s) to export (default: all).",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Hugging Face write token (defaults to HF_TOKEN env or .env).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create private HF repos instead of public repos.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print upload plan JSON and verify model cards exist without uploading.",
    )
    args = parser.parse_args(argv)

    selected = [
        spec
        for spec in DEFAULT_EXPORTS
        if args.models == "all" or spec.slug == args.models
    ]

    if args.dry_run:
        plan = _build_plan(selected, namespace=args.namespace, private=args.private)
        print(json.dumps(plan, indent=2))
        return 0

    hf_token = (
        args.hf_token
        or os.environ.get("HF_TOKEN")
        or _load_dotenv_token(REPO_ROOT / ".env")
    ).strip()
    if not hf_token:
        raise SystemExit(
            "Missing HF_TOKEN. Set HF_TOKEN in env/.env or pass --hf-token <token>."
        )
    if args.namespace == "<hf-namespace>" or not args.namespace.strip():
        raise SystemExit("Pass --namespace <your-hf-username-or-org> for real uploads.")

    results = _upload_from_modal(
        selected,
        namespace=args.namespace.strip(),
        hf_token=hf_token,
        private=args.private,
    )
    print(json.dumps({"uploaded": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
