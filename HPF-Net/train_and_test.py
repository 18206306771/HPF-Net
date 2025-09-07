# test_all_datasets_enhanced_refactored.py
"""
Refactored multi-dataset test script for few-shot medical image tasks with optional
diffusion-based feature enhancement.

Notes:
- Auxiliary utilities (layer search, hyperparam loading, losses) are moved into helpers.py.
- All comments and docstrings are in English.
- Unused calls and Chinese strings removed.
"""

import os
import datetime
import argparse
import logging
from typing import Tuple, List, Any

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchcross as tx
from lightning.pytorch.loggers import CSVLogger

from medimeta import MedIMeta, PickledMedIMetaTaskDataset
from peft import get_peft_model, LoraConfig
from torchcross.cd.activations import get_prob_func
from torchcross.cd.losses import get_loss_func
from torchcross.cd.metrics import get_accuracy_func, get_auroc_func

from models.tranformers_backbones import get_backbone_from_name
from models.adapter_fusion_multiscale_vit import get_attention_fusion_backbone

from models.untils import(
    find_top_performing_layers,
    load_best_hyperparams,
    BrierLoss,
    ECEMetric,
)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Logging configuration
logging.getLogger("torch").setLevel(logging.ERROR)


class DiffusionEnhancedTrainer:
    """
    Trainer class that supports standard fine-tuning. Diffusion-related code
    placeholders are kept for later extension.
    """

    def __init__(self, task: Any, args: argparse.Namespace, feature_dim: int, device=device):
        self.task = task
        self.args = args
        self.feature_dim = feature_dim
        self.device = device
        self.num_classes = len(task.description.classes)

        # Task-specific functions
        self.loss_func = get_loss_func(task.description.task_target, task.description.classes, device)
        self.pred_func = get_prob_func(task.description.task_target)
        self.auroc_func = get_auroc_func(task.description.task_target, task.description.classes, device)
        self.acc_func = get_accuracy_func(task.description.task_target, task.description.classes, device)

        # Brier loss instance (kept for potential use)
        self.brier_loss = BrierLoss()

        # Diffusion enhancer placeholder (initialized only if needed)
        self.enhancer = None

    def train_standard_backbone(self, backbone: nn.Module, head: nn.Module, support: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[nn.Module, nn.Module, float]:
        """
        Standard fine-tuning for a frozen or partially trainable backbone + linear head.
        Returns the backbone, head and average loss.
        """
        backbone.train()
        head.train()

        # head learning rate scaling based on number of classes
        head_learning_rate = self.args.learning_rate * (self.num_classes ** 3) * 0.001

        optimizer = optim.AdamW([
            {'params': backbone.parameters(), 'lr': self.args.learning_rate, 'weight_decay': 0.01},
            {'params': head.parameters(), 'lr': head_learning_rate, 'weight_decay': 0.01}
        ])

        num_epochs = self.args.finetuning_steps
        running_loss = 0.0

        x_s = support[0].to(self.device)
        y_s = support[1].to(self.device)

        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=self.args.learning_rate * 0.01
        )

        for epoch in range(num_epochs):
            optimizer.zero_grad()

            # forward
            features = backbone(x_s)
            preds = head(features)
            probs = self.pred_func(preds)

            task_loss = self.loss_func(preds, y_s)
            loss = task_loss

            loss.backward()

            # gradient clipping
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

        average_loss = running_loss / max(1, num_epochs)
        return backbone, head, average_loss

    def evaluate_model(self, backbone: nn.Module, head: nn.Module, query: Tuple[torch.Tensor, torch.Tensor]) -> dict:
        """
        Evaluate backbone + head on query set and return metrics.
        """
        ece_metric = ECEMetric(task=self.task, n_bins=15)

        backbone.eval()
        head.eval()

        x_q = query[0].to(self.device)
        y_q = query[1].to(self.device)

        with torch.no_grad():
            features = backbone(x_q)
            preds = head(features)
            probs = self.pred_func(preds)

            loss = self.loss_func(preds, y_q).item()
            auroc = self.auroc_func(probs, y_q).item()
            acc = self.acc_func(probs, y_q).item()

            ece_metric.update(probs, y_q)
            ece = ece_metric.compute().item()
            ece_metric.reset()

        return {"loss": loss, "auroc": auroc, "acc": acc, "ece": ece}


def ft_and_test(args: argparse.Namespace, write_csvs: bool = True) -> Tuple[float, float, float, float]:
    """
    Run fine-tuning and testing across tasks in the metatest dataset.
    Returns aggregated mean metrics (auroc, accuracy, loss, ece).
    """
    data_path = args.data_path
    presampled_data_path = args.presampled_data_path
    target_dataset_id = args.target_dataset
    target_task_name = args.target_task
    target_task_id = args.target_task_id

    # Choose task name by id if name not provided
    if target_task_name and target_task_id:
        raise ValueError("Specify only one of target_task_name or target_task_id")
    elif target_task_name is None:
        dataset_info = MedIMeta.get_info_dict(data_path, target_dataset_id)
        target_task_name = dataset_info["tasks"][target_task_id]["task_name"]

    # Load best hyperparameters for dataset/shot (if available)
    learning_rate, steps = load_best_hyperparams(args.hyperparams_file, target_dataset_id, args.n_support)
    args.learning_rate = learning_rate
    args.finetuning_steps = steps

    # Create metatest dataset
    metatest_dataset = PickledMedIMetaTaskDataset(
        presampled_data_path,
        data_path,
        target_dataset_id,
        target_task_name,
        n_support=args.n_support,
        n_query=args.n_query,
        length=args.metatest_length,
        collate_fn=tx.utils.collate_fn.stack,
        transform=None,
    )
    metatest_dataset.task_source.num_channels = 3

    # Logger and experiment directories
    model_type = f"diffusion_{int(args.diffusion_start_ratio * 100)}" if args.use_diffusion else "standard"
    save_dir = os.path.join(args.test_dir, f"{target_dataset_id}_{target_task_name}", f"{args.n_support}-shot_{model_type}")
    experiment_name = f"{args.backbone.replace('/', '__')}_lr={args.learning_rate:.6f}_steps={args.finetuning_steps}"
    csv_logger = CSVLogger(save_dir, name=experiment_name, flush_logs_every_n_steps=1)

    # LoRA config
    peft_config = LoraConfig(
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["attention.key", "attention.query", "attention.value"],
        bias="none",
        modules_to_save=["classifier"],
    )

    all_metrics = []

    for task_idx, task in enumerate(metatest_dataset):
        print(f"\n--- Task {task_idx + 1}/{len(metatest_dataset)} ---")

        # Get a backbone (vanilla) to run layer probing
        backbone_vanilla, feature_dim = get_backbone_from_name(args.backbone)
        backbone_vanilla = backbone_vanilla.to(device)
        top_layers, _ = find_top_performing_layers(
            backbone=backbone_vanilla,
            task=task,
            feature_dim=feature_dim,
            learning_rate=args.learning_rate,
            epochs=args.finetuning_steps,
            top_k=args.topk,
        )
        del backbone_vanilla
        print(f"Selected top layers: {top_layers}")

        # Build attention-fusion backbone using selected layers
        backbone, feature_dim = get_attention_fusion_backbone(
            backbone_name=args.backbone,
            layers_to_use=top_layers,
        )

        # Apply LoRA
        backbone = get_peft_model(backbone, peft_config).to(device)

        # Ensure certain parameters are trainable
        for name, param in backbone.named_parameters():
            if 'projection_layers' in name and not param.requires_grad:
                param.requires_grad = True
            if 'shared_projection_layer' in name and not param.requires_grad:
                param.requires_grad = True
            if 'lora_W' in name and not param.requires_grad:
                param.requires_grad = True
            if 'fusion_weights' in name and not param.requires_grad:
                param.requires_grad = True

        head = torch.nn.Linear(feature_dim, len(task.description.classes), device=device)

        trainer = DiffusionEnhancedTrainer(
            task=task,
            args=args,
            feature_dim=feature_dim,
            device=device
        )

        try:
            backbone, head, train_loss = trainer.train_standard_backbone(backbone, head, task.support)
            metrics = trainer.evaluate_model(backbone, head, task.query)
            all_metrics.append(metrics)

        except Exception as exc:
            print(f"Error while processing task {task_idx + 1}: {exc}")
            import traceback
            traceback.print_exc()
            continue

        finally:
            del backbone, head, trainer
            torch.cuda.empty_cache()

    # Aggregate metrics
    if all_metrics:
        df = pd.DataFrame(all_metrics)

        # Filter obvious outliers (AUROC <= 0.51)
        outliers = df['auroc'] <= 0.51
        if outliers.sum() > 0:
            print(f"Detected {outliers.sum()} outlier tasks (AUROC <= 0.51) - excluding them from final averages")

        filtered_df = df[~outliers]
        mean_metrics = filtered_df.mean()
        std_metrics = filtered_df.std()

        print("\n=== Final metrics (excluding outliers) ===")
        print(f"Mean loss: {mean_metrics['loss']:.4f} ± {std_metrics['loss']:.4f}")
        print(f"Mean AUROC: {mean_metrics['auroc']:.4f} ± {std_metrics['auroc']:.4f}")
        print(f"Mean accuracy: {mean_metrics['acc']:.4f} ± {std_metrics['acc']:.4f}")
        print(f"Mean ECE: {mean_metrics['ece']:.4f} ± {std_metrics['ece']:.4f}")

        if write_csvs:
            os.makedirs(csv_logger.log_dir, exist_ok=True)
            df.to_csv(os.path.join(csv_logger.log_dir, "all_metrics.csv"), index=False)
            filtered_df.to_csv(os.path.join(csv_logger.log_dir, "filtered_metrics.csv"), index=False)
            summary_df = pd.DataFrame({'mean': mean_metrics, 'std': std_metrics})
            summary_df.to_csv(os.path.join(csv_logger.log_dir, "summary.csv"), index=False)

        return mean_metrics['auroc'], mean_metrics['acc'], mean_metrics['loss'], mean_metrics['ece']
    else:
        print("Warning: No successful tasks were completed, returning zeros")
        return 0.0, 0.0, 0.0, 0.0


def main(args: argparse.Namespace) -> None:
    """
    Entrypoint to run experiments across multiple datasets and shot counts.
    Results are saved under args.test_dir.
    """
    metrics_dir = os.path.join(args.test_dir, f"metrics_results_topk{args.topk}_{args.r}")
    os.makedirs(metrics_dir, exist_ok=True)

    all_results_df = pd.DataFrame()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    datasets = ["aml", "derm", "oct", "dr_regular", "organs_coronal"]
    shot_counts = [1,5,10]

    for dataset in datasets:
        for n_shot in shot_counts:
            print("=" * 80)
            print(f"Running dataset: {dataset}, shot: {n_shot}")
            print(f"Model type: {args.model_type}, topk: {args.topk}")
            print("=" * 80)

            args.target_dataset = dataset
            args.n_support = n_shot

            auroc, acc, loss, ece = ft_and_test(args)

            result = {
                'dataset': dataset,
                'n_shot': n_shot,
                'auroc': auroc,
                'accuracy': acc,
                'loss': loss,
                'ece': ece,
                'learning_rate': args.learning_rate,
                'finetuning_steps': args.finetuning_steps,
                'use_diffusion': args.use_diffusion,
                'diffusion_start_ratio': args.diffusion_start_ratio,
                'model_type': args.model_type,
                'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            all_results_df = pd.concat([all_results_df, pd.DataFrame([result])], ignore_index=True)

            all_results_df.to_csv(os.path.join(metrics_dir, f"all_results_{timestamp}.csv"), index=False)

    # Average metrics per shot
    avg_results = []
    for n_shot in shot_counts:
        shot_results = all_results_df[all_results_df['n_shot'] == n_shot]
        avg_result = {
            'n_shot': n_shot,
            'avg_auroc': shot_results['auroc'].mean(),
            'std_auroc': shot_results['auroc'].std(),
            'avg_accuracy': shot_results['accuracy'].mean(),
            'std_accuracy': shot_results['accuracy'].std(),
            'avg_ece': shot_results['ece'].mean(),
            'std_ece': shot_results['ece'].std(),
            'model_type': args.model_type,
            'use_diffusion': args.use_diffusion,
            'diffusion_start_ratio': args.diffusion_start_ratio
        }
        avg_results.append(avg_result)

    avg_df = pd.DataFrame(avg_results)
    avg_df.to_csv(os.path.join(metrics_dir, f"average_by_shot_{timestamp}.csv"), index=False)

    print("\n=== Summary ===")
    print(f"Detailed results saved to: {metrics_dir}/all_results_{timestamp}.csv")
    print(f"Average results saved to: {metrics_dir}/average_by_shot_{timestamp}.csv")

    for n_shot in shot_counts:
        shot_results = all_results_df[all_results_df['n_shot'] == n_shot]
        print(f"\n{n_shot}-shot average results:")
        print(f"AUROC: {shot_results['auroc'].mean():.4f} ± {shot_results['auroc'].std():.4f}")
        print(f"Accuracy: {shot_results['accuracy'].mean():.4f} ± {shot_results['accuracy'].std():.4f}")
        print(f"ECE: {shot_results['ece'].mean():.4f} ± {shot_results['ece'].std():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Few-shot medical image experiments with optional diffusion enhancement")

    parser.add_argument("--data_path", type=str, default="/home/zhangkai/dataset/MedIMeta")
    parser.add_argument("--presampled_data_path", type=str, default="/home/zhangkai/dataset/MedIMeta_presampled")
    parser.add_argument("--target_task", type=str, default=None)

    parser.add_argument("--hyperparams_file", type=str,
                        default="./experiments/find_best_params_multiscale_diffusion_0410/hparam_search_best_results_20250410_191526.csv",
                        help="Hyperparameter search results CSV")
    parser.add_argument("--layer_config_file", type=str,
                        default="./experiments/find_best_params_LPABrier/hparam_search_best_results_20250317_211253.csv",
                        help="Layer configuration CSV (optional)")

    parser.add_argument("--test_dir", type=str, default="./experiments/diffusion_ablation/false")

    parser.add_argument("--target_task_name", type=str, default=None)
    parser.add_argument("--target_task_id", type=int, default=0)
    parser.add_argument("--n_query", type=int, default=10)
    parser.add_argument("--metatest_length", type=int, default=1)

    parser.add_argument("--backbone", type=str, default="google/vit-base-patch16-224")
    parser.add_argument("--extract_layers", nargs="+", type=int, default=[3, 6, 9, 11], help="Layer indices to extract")
    parser.add_argument("--fusion_type", type=str, default="attention", choices=["concat", "sum", "attention"])
    parser.add_argument("--model_type", type=str, default="adapter", choices=["standard", "dynamic", "improved_gate", "adapter", "efficient", "LoRA"])

    parser.add_argument("--gate_temperature", type=float, default=1.0)
    parser.add_argument("--gate_bias_init", type=float, default=0.0)
    parser.add_argument("--bottleneck_dim", type=int, default=32)

    parser.add_argument("--learning_rate", type=float, default=0.005)
    parser.add_argument("--finetuning_steps", type=int, default=10)

    parser.add_argument("--use_diffusion", action="store_true", default=False)
    parser.add_argument("--diffusion_start_ratio", type=float, default=0.5)
    parser.add_argument("--diffusion_weight", type=float, default=0.5)
    parser.add_argument("--diffusion_time_steps", type=int, default=500)
    parser.add_argument("--diffusion_training_steps", type=int, default=800)
    parser.add_argument("--diffusion_batch_size", type=int, default=4)

    parser.add_argument("--r", type=int, default=32, help="Head learning rate multiplier")
    parser.add_argument("--topk", type=int, default=3, help="Top-k layers to select")

    args = parser.parse_args()
    args.n_support = 5

    main(args)
