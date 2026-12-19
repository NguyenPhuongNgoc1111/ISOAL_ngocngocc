import sys
import csv
import hashlib
import json
import numpy as np
import os
import torch
from arguments import parse_option
from ISO import (
    create_round0_transition_matrices,
    query,
    transition_calibration_indices,
)
from model import set_model
from loader import (
    ANNOTATION_AI_FULL,
    ANNOTATION_AI_WEAK,
    ANNOTATION_HUMAN_FULL,
    add_full_pred_weak_labels,
    download_dataset,
    set_test_loader,
)
from train_nn import train, test
from utils import set_reproductibility, Logger
from aircraft import initial_aircraft
from cub200 import initial_cub
from mammal import initial_mammal
from insect_mini import initial_insect_mini

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

ROUND0_SAMPLES_PER_CLASS = 3

def dataset_artifact_suffix(dataset):
    if dataset == 'cub200':
        return 'cub'
    if dataset == 'aircraft':
        return 'air'
    if dataset == 'mammal':
        return 'mammal'
    if dataset == 'insect_mini':
        return 'insect_mini'
    raise ValueError(f"Unsupported dataset: {dataset}")

def dataset_label_paths(dataset):
    if dataset == 'cub200':
        return {
            'weak': os.path.join('result', 'cub_predicted_weak_labels.npy'),
            'full': os.path.join('result', 'cub_predicted_full_labels.npy'),
        }
    if dataset == 'aircraft':
        return {
            'weak': os.path.join('result', 'air_predicted_weak_labels.npy'),
            'full': os.path.join('result', 'air_predicted_full_labels.npy'),
        }
    if dataset == 'mammal':
        return {
            'weak': os.path.join('result', 'mammal', 'predict_weak_labels_family.npy'),
            'full': os.path.join('result', 'mammal', 'predict_full_label_species.npy'),
        }
    if dataset == 'insect_mini':
        return {
            'weak': os.path.join(
                'result', 'Gemini_label', 'insect_mini',
                'predict_weak_labels_order.npy',
            ),
            'full': os.path.join(
                'result', 'Gemini_label', 'insect_mini',
                'predict_full_label_family.npy',
            ),
        }
    raise ValueError(f"Unsupported dataset: {dataset}")

def checkpoint_payload(
    args,
    round_idx,
    model,
    annotation_type,
    history,
    val_acc,
    test_acc,
    T_weak,
    T_full,
    T_ai_full_weak,
):
    return {
        "round": round_idx,
        "model_state_dict": model.state_dict(),
        "annotation_type": annotation_type.copy(),
        "history": history,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "transition_matrix_weak": T_weak,
        "transition_matrix_full": T_full,
        "transition_matrix_ai_full_weak": T_ai_full_weak,
        "args": vars(args).copy(),
    }

def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)

def weak_annotation_configuration(args):
    if args.no_vlm_labels:
        return "Human-Weak", args.cost_human_weak
    return "VLM-Weak", args.cost_weak

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def validate_round0_indices(indices, labels_full, samples_per_class):
    indices = np.asarray(indices)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Round-0 indices must be a one-dimensional integer array.")
    if len(indices) != len(np.unique(indices)):
        raise ValueError("Round-0 indices contain duplicates.")
    if np.any(indices < 0) or np.any(indices >= len(labels_full)):
        raise ValueError("Round-0 indices are outside the active-learning training pool.")

    selected_labels = labels_full[indices]
    for class_id in np.unique(labels_full):
        expected = min(samples_per_class, int(np.sum(labels_full == class_id)))
        actual = int(np.sum(selected_labels == class_id))
        if actual != expected:
            raise ValueError(
                f"Round-0 selection for class {class_id} has {actual} samples; "
                f"expected {expected}."
            )
    return indices

def write_run_manifest(args, y_train, weak_annotation_name, effective_cost_weak, round0_full_path):
    label_files = {}
    if not args.no_vlm_labels:
        for label_kind, path in dataset_label_paths(args.dataset).items():
            label_files[label_kind] = {
                "path": path,
                "sha256": sha256_file(path),
            }

    manifest = {
        "schema_version": 1,
        "args": vars(args).copy(),
        "annotation_costs": {
            "human_full": 1.0,
            "human_weak": args.cost_human_weak,
            "vlm_weak": None if args.no_vlm_labels else args.cost_weak,
            "vlm_full": None if args.no_vlm_labels else args.cost_weak,
            "effective_weak_source": weak_annotation_name,
            "effective_weak_cost": effective_cost_weak,
        },
        "round_definition": {
            "round_0": "initial Human-Full seed set (no acquisition budget)",
            "round_1_to_n": "one annotation acquisition with the configured budget",
        },
        "round0_selection": {
            "path": round0_full_path,
            "sha256": sha256_file(round0_full_path),
            "samples_per_class": ROUND0_SAMPLES_PER_CLASS,
            "selection_seed": args.round0_selection_seed,
        },
        "transition_matrix_calibration": {
            "source": args.transition_matrix_source,
            "diagnostic_oracle": args.transition_matrix_source == "oracle_train",
            "smoothing_alpha": args.transition_matrix_smoothing_alpha,
        },
        "train_label_coverage": {
            "weak_available": int(np.sum(y_train["weak_pred"] != -1)),
            "weak_total": int(len(y_train["weak_pred"])),
            "full_available": int(np.sum(y_train["full_pred"] != -1)),
            "full_total": int(len(y_train["full_pred"])),
        },
        "ai_full_to_weak": {
            "mode": args.ai_full_to_weak_mode,
            "enabled": args.ai_full_to_weak_mode != "none",
            "mapped_label_available": int(
                np.sum(y_train.get("full_pred_weak", np.array([], dtype=int)) != -1)
            ),
            "weak_loss": (
                "forward_correction"
                if args.ai_full_to_weak_mode != "none"
                else None
            ),
            "weak_transition_source": {
                "none": None,
                "shared_tweak": "T_weak_from_direct_vlm_weak",
                "mapped_tweak": "T_full_to_weak_from_mapped_vlm_full",
            }[args.ai_full_to_weak_mode],
        },
        "label_files": label_files,
    }
    manifest_path = os.path.join(args.output_dir, "run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

def append_round_metrics(path, round_idx, val_acc, test_acc, annotation_type):
    rows_by_round = {}
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows_by_round[int(row["round"])] = row

    rows_by_round[round_idx] = {
        "round": round_idx,
        "val_accuracy": f"{val_acc:.10f}",
        "test_accuracy": f"{test_acc:.10f}",
        "weak_count": int(np.sum(annotation_type == ANNOTATION_AI_WEAK)),
        "vlm_full_count": int(np.sum(annotation_type == ANNOTATION_AI_FULL)),
        "human_full_count": int(np.sum(annotation_type == ANNOTATION_HUMAN_FULL)),
    }
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "round", "val_accuracy", "test_accuracy",
            "weak_count", "vlm_full_count", "human_full_count",
        ])
        writer.writeheader()
        for completed_round in sorted(rows_by_round):
            writer.writerow(rows_by_round[completed_round])

def refresh_round0_transition_matrices(
    y_train,
    round0_full_path,
    transition_matrix_weak_path,
    transition_matrix_full_path,
    num_classes,
    num_super_classes,
    smoothing_alpha,
    ai_full_to_weak_mode,
    transition_matrix_full_to_weak_path,
    transition_matrix_source,
):
    try:
        seed_indices_full = np.load(round0_full_path)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    calibration_indices = transition_calibration_indices(
        y_train=y_train,
        round0_indices=seed_indices_full,
        source=transition_matrix_source,
    )
    print(
        "Refreshing transition matrices from "
        f"{transition_matrix_source} ({len(calibration_indices)} samples) "
        f"with smoothing alpha={smoothing_alpha}."
    )
    create_round0_transition_matrices(
        y_train=y_train,
        selected_indices=calibration_indices,
        num_classes=num_classes,
        num_super_classes=num_super_classes,
        transition_matrix_weak_path=transition_matrix_weak_path,
        transition_matrix_full_path=transition_matrix_full_path,
        smoothing_alpha=smoothing_alpha,
        transition_matrix_full_to_weak_path=(
            transition_matrix_full_to_weak_path
            if ai_full_to_weak_mode == 'mapped_tweak'
            else None
        ),
    )

def main():
    
    args = parse_option()
    sys.stdout = Logger(file_path=f'{args.output_dir}/log.txt')
    sys.stderr = sys.stdout
    print(f'argument: {args}')

    history_dir = os.path.join(args.output_dir, "history")
    checkpoint_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(history_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    use_transition_matrix = not args.no_transition_matrix
    use_vlm_labels = not args.no_vlm_labels
    weak_annotation_name, effective_cost_weak = weak_annotation_configuration(args)
    best_overall_val_acc = -1.0

    set_reproductibility(seed=args.seed)

    print(f'dataset: {args.dataset}')
    X_train, y_train, X_val, y_val, X_test, y_test = download_dataset(
        dataset=args.dataset,
        use_vlm_labels=use_vlm_labels)

    if args.ai_full_to_weak_mode != 'none':
        add_full_pred_weak_labels(
            y_train=y_train,
            y_val=y_val,
            num_classes=args.num_classes,
        )

    if args.no_ai_full:
        print('AI-Full disabled. Masking predicted full labels.')
        y_train['full_pred'] = np.full_like(y_train['full_pred'], -1)
        y_val['full_pred'] = np.full_like(y_val['full_pred'], -1)

    artifact_suffix = dataset_artifact_suffix(args.dataset)
    round0_full_path = args.round0_full_path or os.path.join(
        args.output_dir, f"round0_full_{artifact_suffix}.npy"
    )
    round0_full_path = os.path.normpath(round0_full_path)
    transition_matrix_weak_path = os.path.join(args.output_dir, f"transition_matrix_round0_{artifact_suffix}.npy")
    transition_matrix_full_path = os.path.join(args.output_dir, f"transition_matrix_full_round0_{artifact_suffix}.npy")
    transition_matrix_full_to_weak_path = os.path.join(
        args.output_dir,
        f"transition_matrix_full_to_weak_round0_{artifact_suffix}.npy",
    )
    print(f'use transition matrix: {use_transition_matrix}')
    print(f'transition matrix smoothing alpha: {args.transition_matrix_smoothing_alpha}')
    print(f'transition matrix source: {args.transition_matrix_source}')
    print(f'Round-0 selection seed: {args.round0_selection_seed}')
    print(f'use VLM weak labels: {use_vlm_labels}')
    print(f'weak annotation source: {weak_annotation_name}')
    if args.no_vlm_labels:
        print('VLM annotation cost: N/A (VLM labels disabled)')
    else:
        print(f'VLM annotation cost: {args.cost_weak}')
    print(f'Human-Weak annotation cost: {args.cost_human_weak}')
    print(f'effective weak annotation cost: {effective_cost_weak}')
    print(f'available AI-Full labels: {np.sum(y_train["full_pred"] != -1)}/{len(y_train["full_pred"])}')
    print(f'AI-Full-to-weak mode: {args.ai_full_to_weak_mode}')
    if args.ai_full_to_weak_mode != 'none':
        print(
            'available mapped AI-Full weak labels: '
            f'{np.sum(y_train["full_pred_weak"] != -1)}/'
            f'{len(y_train["full_pred_weak"])}'
        )
        if args.ai_full_to_weak_mode == 'shared_tweak':
            print('mapped AI-Full weak loss uses the direct VLM-Weak T_weak')
        else:
            print('mapped AI-Full weak loss uses its dedicated Round-0 T_full_to_weak')
    if args.dataset == 'cub200':
        print("Checking initial file for CUB200...")
        initial_cub(labels_full=y_train['full'], k=ROUND0_SAMPLES_PER_CLASS,
                    seed=args.round0_selection_seed,
                    save_dir=os.path.dirname(round0_full_path) or ".",
                    index_filename=os.path.basename(round0_full_path))
    elif args.dataset == 'aircraft':
        print("Checking initial file for Aircraft...")
        initial_aircraft(labels_full=y_train['full'], k=ROUND0_SAMPLES_PER_CLASS,
                         seed=args.round0_selection_seed,
                         save_dir=os.path.dirname(round0_full_path) or ".",
                         index_filename=os.path.basename(round0_full_path))
    elif args.dataset == 'mammal':
        print("Checking initial file for iNat21 Mammal...")
        initial_mammal(labels_full=y_train['full'], k=ROUND0_SAMPLES_PER_CLASS,
                       seed=args.round0_selection_seed,
                       save_dir=os.path.dirname(round0_full_path) or ".",
                       index_filename=os.path.basename(round0_full_path))
    elif args.dataset == 'insect_mini':
        print("Checking initial file for iNat21 Insect-mini...")
        initial_insect_mini(
            labels_full=y_train['full'],
            k=ROUND0_SAMPLES_PER_CLASS,
            seed=args.round0_selection_seed,
            save_dir=os.path.dirname(round0_full_path) or ".",
            index_filename=os.path.basename(round0_full_path),
        )

    round0_indices = validate_round0_indices(
        np.load(round0_full_path), y_train['full'], ROUND0_SAMPLES_PER_CLASS
    )
    print(
        f"Validated shared Round-0 Human-Full set: {len(round0_indices)} samples, "
        f"sha256={sha256_file(round0_full_path)}"
    )
    write_run_manifest(
        args, y_train, weak_annotation_name, effective_cost_weak, round0_full_path
    )
        
    val_loader = set_test_loader(X=X_val, y=y_val, 
                                 image_size=args.image_size, 
                                 batch_size=args.batch_size, 
                                 num_workers=args.num_workers)
    test_loader = set_test_loader(X=X_test, y=y_test, 
                                 image_size=args.image_size, 
                                 batch_size=args.batch_size, 
                                 num_workers=args.num_workers)
    
    model = set_model(model_backbone=args.model_backbone, 
                      num_classes=args.num_classes, 
                      num_super_classes=args.num_super_classes).to(args.device)
    
    annotation_type = np.zeros(len(X_train), dtype=int)  # 0: unlabeled, 1: AI-Weak, 2: AI-Full, 3: Human-Full
    start_round = 0

    latest_checkpoint_path = os.path.join(checkpoint_dir, "latest.pt")
    best_checkpoint_path = os.path.join(checkpoint_dir, "best_overall.pt")
    metrics_path = os.path.join(args.output_dir, "round_metrics.csv")
    if args.resume and os.path.exists(latest_checkpoint_path):
        checkpoint = load_checkpoint(latest_checkpoint_path, args.device)
        start_round = int(checkpoint.get("round", 0))
        annotation_type = checkpoint["annotation_type"].copy()
        model.load_state_dict(checkpoint["model_state_dict"])
        best_overall_val_acc = float(checkpoint.get("val_acc", best_overall_val_acc))
        if os.path.exists(best_checkpoint_path):
            best_checkpoint = load_checkpoint(best_checkpoint_path, args.device)
            best_overall_val_acc = float(best_checkpoint.get("val_acc", best_overall_val_acc))
        print(f"Resuming from {latest_checkpoint_path} at completed round {start_round}/{args.num_rounds}.")
        if use_transition_matrix:
            refresh_round0_transition_matrices(
                y_train=y_train,
                round0_full_path=round0_full_path,
                transition_matrix_weak_path=transition_matrix_weak_path,
                transition_matrix_full_path=transition_matrix_full_path,
                num_classes=args.num_classes,
                num_super_classes=args.num_super_classes,
                smoothing_alpha=args.transition_matrix_smoothing_alpha,
                ai_full_to_weak_mode=args.ai_full_to_weak_mode,
                transition_matrix_full_to_weak_path=(
                    transition_matrix_full_to_weak_path
                ),
                transition_matrix_source=args.transition_matrix_source,
            )
        if start_round >= args.num_rounds:
            print("Requested num_rounds already completed. Nothing to do.")
            return
    elif args.resume:
        print(f"Resume requested, but {latest_checkpoint_path} was not found. Starting from round 0.")

    for round in range(start_round, args.num_rounds):
        print('----------------------------------------------')
        print(f'Round: {round+1}/{args.num_rounds}')
        
        # ---- annotation ----
        print('query...')
        annotation_type = query(round=round,
                                budget=args.budget,
                                cost_weak=effective_cost_weak,
                                X_train=X_train,
                                y_train=y_train,
                                annotation_type=annotation_type,
                                val_loader=val_loader,
                                model=model,
                                num_classes=args.num_classes, 
                                num_super_classes=args.num_super_classes,
                                optimizer=args.optimizer,
                                lr=args.lr,
                                image_size=args.image_size, 
                                batch_size=args.batch_size, 
                                num_workers=args.num_workers, 
                                num_epochs=args.num_epochs,
                                uncertainty=args.uncertainty,
                                device=args.device,
                                round0_full_path=round0_full_path,
                                transition_matrix_weak_path=transition_matrix_weak_path,
                                transition_matrix_full_path=transition_matrix_full_path,
                                use_transition_matrix=use_transition_matrix,
                                transition_matrix_smoothing_alpha=args.transition_matrix_smoothing_alpha,
                                seed=args.seed,
                                ai_full_to_weak_mode=args.ai_full_to_weak_mode,
                                transition_matrix_full_to_weak_path=(
                                    transition_matrix_full_to_weak_path
                                ),
                                transition_matrix_source=args.transition_matrix_source)

        print(f'number of {weak_annotation_name} supervision: %d/%d (%.2f%%)'%(
            sum(annotation_type==ANNOTATION_AI_WEAK), len(X_train),
            (sum(annotation_type==ANNOTATION_AI_WEAK)/len(X_train))*100))
        
        print('number of AI-Full supervision: %d/%d (%.2f%%)'%(
            sum(annotation_type==ANNOTATION_AI_FULL), len(X_train),
            (sum(annotation_type==ANNOTATION_AI_FULL)/len(X_train))*100))

        print('number of Human-Full supervision: %d/%d (%.2f%%)'%(
            sum(annotation_type==ANNOTATION_HUMAN_FULL), len(X_train),
            (sum(annotation_type==ANNOTATION_HUMAN_FULL)/len(X_train))*100))

        if args.ai_full_to_weak_mode != 'none':
            mapped_ai_full_weak_count = int(
                np.sum(annotation_type == ANNOTATION_AI_FULL)
            )
            effective_weak_head_count = int(
                np.sum(annotation_type == ANNOTATION_AI_WEAK)
                + mapped_ai_full_weak_count
                + np.sum(annotation_type == ANNOTATION_HUMAN_FULL)
            )
            print(
                'number of mapped AI-Full-to-Weak supervision: '
                f'{mapped_ai_full_weak_count}/{len(X_train)} '
                f'({mapped_ai_full_weak_count / len(X_train) * 100:.2f}%)'
            )
            print(
                'effective weak-head supervision '
                '(VLM-Weak + mapped VLM-Full + Human-Full): '
                f'{effective_weak_head_count}/{len(X_train)} '
                f'({effective_weak_head_count / len(X_train) * 100:.2f}%)'
            )
        
        T_weak = None
        T_full = None
        T_ai_full_weak = None
        
        if use_transition_matrix and os.path.exists(transition_matrix_weak_path):
            try:
                print(f"Loading AI-Weak transition matrix from {transition_matrix_weak_path}...")
                T_weak = np.load(transition_matrix_weak_path)
                print(f"Loaded AI-Weak transition matrix for Round {round+1}, shape:", T_weak.shape)
            except Exception as e:
                print(f"Error loading AI-Weak matrix: {e}")
                T_weak = None
        elif not use_transition_matrix:
            print("Transition matrix disabled.")
        else:
            print(f"File {transition_matrix_weak_path} not found!")

        if use_transition_matrix and os.path.exists(transition_matrix_full_path):
            try:
                print(f"Loading AI-Full transition matrix from {transition_matrix_full_path}...")
                T_full = np.load(transition_matrix_full_path)
                print(f"Loaded AI-Full transition matrix for Round {round+1}, shape:", T_full.shape)
            except Exception as e:
                print(f"Error loading AI-Full matrix: {e}")
                T_full = None
        elif not use_transition_matrix:
            pass
        else:
            print(f"File {transition_matrix_full_path} not found!")

        if args.ai_full_to_weak_mode == 'shared_tweak':
            if T_weak is None:
                raise RuntimeError(
                    "shared_tweak requires a valid Round-0 T_weak matrix."
                )
            T_ai_full_weak = T_weak
            print("Mapped AI-Full weak labels will use T_weak.")
        elif args.ai_full_to_weak_mode == 'mapped_tweak':
            if not os.path.exists(transition_matrix_full_to_weak_path):
                raise FileNotFoundError(
                    "mapped_tweak requires the Round-0 matrix: "
                    f"{transition_matrix_full_to_weak_path}"
                )
            T_ai_full_weak = np.load(
                transition_matrix_full_to_weak_path,
                allow_pickle=False,
            )
            expected_shape = (
                args.num_super_classes,
                args.num_super_classes,
            )
            if T_ai_full_weak.shape != expected_shape:
                raise ValueError(
                    f"Invalid T_full_to_weak shape {T_ai_full_weak.shape}; "
                    f"expected {expected_shape}."
                )
            print(
                "Loaded mapped AI-Full weak transition matrix for "
                f"Round {round+1}, shape: {T_ai_full_weak.shape}"
            )

        # ---- training ----
        print('training...')
        
        model = model.init().to(args.device)
        model, val_acc, history = train(X_train=X_train,
                                                y_train=y_train,
                                                annotation_type=annotation_type,
                                                val_loader=val_loader,
                                                model=model,
                                                num_classes=args.num_classes, 
                                                num_super_classes=args.num_super_classes,
                                                optimizer=args.optimizer,
                                                lr=args.lr,
                                                image_size=args.image_size,
                                                batch_size=args.batch_size,
                                                num_workers=args.num_workers,
                                                num_epochs=args.num_epochs,
                                                device=args.device,
                                                transition_matrix_weak=T_weak,
                                                transition_matrix_full=T_full,
                                                include_ai_full_in_weak=(
                                                    args.ai_full_to_weak_mode != 'none'
                                                ),
                                                transition_matrix_ai_full_weak=(
                                                    T_ai_full_weak
                                                ),
                                                seed=args.seed)
        
        np.savez(os.path.join(history_dir, f"round_{round+1}_history.npz"),
         train_weak_acc = history["train_weak_acc"],
         val_weak_acc = history["val_weak_acc"],
         train_full_acc = history["train_full_acc"],
         val_full_acc = history["val_full_acc"])
        
        # ---- test ----
        test_acc = test(test_loader=test_loader,
                        model=model,
                        device=args.device)
        print(f'test accuracy: {test_acc:.2f} %')
        append_round_metrics(
            metrics_path,
            round_idx=round,
            val_acc=val_acc,
            test_acc=test_acc,
            annotation_type=annotation_type,
        )

        checkpoint = checkpoint_payload(
            args=args,
            round_idx=round + 1,
            model=model,
            annotation_type=annotation_type,
            history=history,
            val_acc=val_acc,
            test_acc=test_acc,
            T_weak=T_weak,
            T_full=T_full,
            T_ai_full_weak=T_ai_full_weak,
        )
        round_checkpoint_path = os.path.join(checkpoint_dir, f"round_{round+1}_best.pt")
        torch.save(checkpoint, round_checkpoint_path)
        torch.save(checkpoint, latest_checkpoint_path)
        print(f"Saved round checkpoint to {round_checkpoint_path}")

        if val_acc >= best_overall_val_acc:
            best_overall_val_acc = val_acc
            torch.save(checkpoint, best_checkpoint_path)
            print(f"Saved best-overall checkpoint to {best_checkpoint_path}")

    print('----------------------------------------------')


if __name__ == '__main__':
    main()
