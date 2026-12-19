import argparse
import torch

from loader import download_dataset, set_test_loader
from model import set_model
from train_nn import test


def dataset_defaults(dataset):
    if dataset == "cub200":
        return 200, 70, 224
    if dataset == "aircraft":
        return 100, 30, 224
    raise ValueError(f"Unsupported dataset: {dataset}")


def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def main():
    parser = argparse.ArgumentParser("evaluate a saved checkpoint without retraining")
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--dataset", default=None, choices=["cub200", "aircraft"])
    parser.add_argument("--model_backbone", default=None, type=str)
    parser.add_argument("--batch_size", default=None, type=int)
    parser.add_argument("--num_workers", default=None, type=int)
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu"
    checkpoint = load_checkpoint(args.checkpoint, device)
    saved_args = checkpoint.get("args", {})

    dataset = args.dataset or saved_args.get("dataset")
    model_backbone = args.model_backbone or saved_args.get("model_backbone")
    batch_size = args.batch_size or saved_args.get("batch_size", 32)
    num_workers = args.num_workers if args.num_workers is not None else saved_args.get("num_workers", 4)
    use_vlm_labels = not saved_args.get("no_vlm_labels", False)

    if dataset is None or model_backbone is None:
        raise ValueError("Checkpoint does not contain dataset/model_backbone. Pass them explicitly.")

    num_classes, num_super_classes, image_size = dataset_defaults(dataset)
    model = set_model(
        model_backbone=model_backbone,
        num_classes=num_classes,
        num_super_classes=num_super_classes,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, _, _, _, X_test, y_test = download_dataset(
        dataset=dataset,
        use_vlm_labels=use_vlm_labels,
    )
    test_loader = set_test_loader(
        X=X_test,
        y=y_test,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    test_acc = test(model=model, test_loader=test_loader, device=device)

    print(f"checkpoint: {args.checkpoint}")
    print(f"round: {checkpoint.get('round')}")
    print(f"saved val_acc: {checkpoint.get('val_acc')}")
    print(f"saved test_acc: {checkpoint.get('test_acc')}")
    print(f"recomputed test_acc: {test_acc:.2f} %")


if __name__ == "__main__":
    main()
