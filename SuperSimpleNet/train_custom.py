import os
import copy
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
import cv2
import glob
import shutil
import random
import yaml

import torch
import torch.nn.functional as F
from pytorch_lightning import LightningDataModule, seed_everything

from torchmetrics import AveragePrecision, Metric
from anomalib.metrics import AUROC, AUPRO

from datamodules.custom import Custom

from model.supersimplenet import SuperSimpleNet

from common.visualizer import Visualizer
from common.results_writer import ResultsWriter
from common.loss import focal_loss
from types import SimpleNamespace

LOG_WANDB = False
if LOG_WANDB:
    import wandb

import argparse
def parse_args():
    parser = argparse.ArgumentParser(description="Train SuperSimpleNet with custom configurations.")
    parser.add_argument("--wandb_project", type=str, default="icpr", help="WandB project name")
    parser.add_argument("--datasets_folder", type=str, default="/content/datasets", help="Path to datasets folder")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of workers for data loading")
    parser.add_argument("--setup_name", type=str, default="superSimpleNet", help="Setup name")
    parser.add_argument("--image_size", type=int, default=256, help="Image size")
    parser.add_argument("--batch", type=int, default=4, help="Batch size")
    parser.add_argument("--epochs", type=int, default=300, help="Number of epochs")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--results_save_path", type=str, default="./results", help="Path to save results")
    parser.add_argument("--flips", action="store_true", help="Enable random flips")
    return parser.parse_args()

def train(
    config,
    model: SuperSimpleNet,
    epochs: int,
    datamodule: LightningDataModule,
    device: str,
    image_metrics: dict[str, Metric],
    pixel_metrics: dict[str, Metric],
    th: float = 0.5,
    clip_grad: bool = True,
    eval_step_size: int = 4,
    patience: int = 10,  # Early stopping patience
):
    model.to(device)
    optimizer, scheduler = model.get_optimizers()

    model.train()
    train_loader = datamodule.train_dataloader()

    best_metric = 0
    epochs_without_improvement = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        with tqdm(
            total=len(train_loader),
            desc=str(epoch) + "/" + str(epochs),
            miniters=int(1),
            unit="batch",
        ) as prog_bar:
            for i, batch in enumerate(train_loader):
                optimizer.zero_grad()

                image_batch = batch["image"].to(device)

                # best downsampling proposed by DestSeg
                mask = batch["mask"].to(device).type(torch.float32)
                mask = F.interpolate(
                    mask.unsqueeze(1),
                    size=(model.fh, model.fw),
                    mode="bilinear",
                    align_corners=False,
                )
                mask = torch.where(
                    mask < 0.5, torch.zeros_like(mask), torch.ones_like(mask)
                )

                label = batch["label"].to(device).type(torch.float32)

                anomaly_map, score, mask, label = model.forward(
                    image_batch, mask, label
                )

                # adjusted truncated l1: mask + flipped sign (ano->pos, good->neg)
                normal_scores = anomaly_map[mask == 0]
                anomalous_scores = anomaly_map[mask > 0]
                true_loss = torch.clip(normal_scores + th, min=0)
                fake_loss = torch.clip(-anomalous_scores + th, min=0)

                if len(true_loss):
                    true_loss = true_loss.mean()
                else:
                    true_loss = 0
                if len(fake_loss):
                    fake_loss = fake_loss.mean()
                else:
                    fake_loss = 0

                loss = (
                    true_loss
                    + fake_loss
                    + focal_loss(torch.sigmoid(anomaly_map), mask)
                    + focal_loss(torch.sigmoid(score), label)
                )

                loss.backward()

                if clip_grad:
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                else:
                    norm = None

                optimizer.step()

                total_loss += loss.detach().cpu().item()

                output = {
                    "batch_loss": np.round(loss.data.cpu().detach().numpy(), 5),
                    "avg_loss": np.round(total_loss / (i + 1), 5),
                    "norm": norm,
                }

                prog_bar.set_postfix(**output)
                prog_bar.update(1)

            if (epoch + 1) % eval_step_size == 0:
                results = test(
                    model=model,
                    datamodule=datamodule,
                    device=device,
                    image_metrics=image_metrics,
                    pixel_metrics=pixel_metrics,
                    normalize=True,
                )

                 # Sử dụng metric AUPRO và P-AUROC để đánh giá mô hình
                AUPRO = results.get("AUPRO", 0)
                P_AUROC = results.get("P-AUROC", 0)  # Mặc định là 0 nếu không tìm thấy
                current_metric = 0.7*AUPRO + 0.3*P_AUROC
                # Early stopping logic dựa trên metric
                if current_metric > best_metric:  # Với AUROC, giá trị cao hơn là tốt hơn
                    print("save best model", AUPRO, P_AUROC)
                    best_metric = current_metric
                    epochs_without_improvement = 0
                    # Lưu mô hình tốt nhất
                    model.save_model(
                        Path(config["results_save_path"])
                        / config["setup_name"]
                        / "checkpoints"
                        / config["dataset"]
                        / config["category"]
                        / "best.pt"
                    )

                    normalization_params = {
                        "anomaly_map_min": results.get("anomaly_map_min", 0),
                        "anomaly_map_max": results.get("anomaly_map_max", 0),
                        "score_min": results.get("score_min", 0),
                        "score_max": results.get("score_max", 0),
                        "seg_score_min": results.get("seg_score_min", 0),
                        "seg_score_max": results.get("seg_score_max", 0)
                    }
                    with open(Path(config["results_save_path"])
                            / config["setup_name"]
                            / "checkpoints"
                            / config["dataset"]
                            / config["category"]
                            / "best.yaml", "w") as f:
                        yaml.dump(normalization_params, f, default_flow_style=False)

                else:
                    epochs_without_improvement += 1

                if epochs_without_improvement >= patience:
                    print(f"Early stopping triggered after {epoch + 1} epochs.")
                    break
                if LOG_WANDB:
                    wandb.log({**results, **output})
            else:
                if LOG_WANDB:
                    wandb.log(output)
        scheduler.step()

    return results


@torch.no_grad()
def test(
    model: SuperSimpleNet,
    datamodule: LightningDataModule,
    device: str,
    image_metrics: dict[str, Metric],
    pixel_metrics: dict[str, Metric],
    normalize: bool = True,
    image_save_path: Path = None,
    score_save_path: Path = None,
):
    model.to(device)
    model.eval()

    # for anomaly map max as image score
    seg_image_metrics = {}

    for m_name, metric in image_metrics.items():
        metric.cpu()
        metric.reset()

        seg_image_metrics[f"seg-{m_name}"] = copy.deepcopy(metric)

    for metric in pixel_metrics.values():
        metric.cpu()
        metric.reset()

    test_loader = datamodule.test_dataloader()
    results = {
        "anomaly_map": [],
        "gt_mask": [],
        "score": [],
        "seg_score": [],
        "label": [],
        "image_path": [],
        "mask_path": [],
    }
    for batch in tqdm(test_loader, position=0, leave=True):
        image_batch = batch["image"].to(device)
        anomaly_map, anomaly_score = model.forward(image_batch)

        anomaly_map = anomaly_map.detach().cpu()
        anomaly_score = anomaly_score.detach().cpu()

        results["anomaly_map"].append(anomaly_map.detach().cpu())
        results["gt_mask"].append(batch["mask"].detach().cpu())

        results["score"].append(torch.sigmoid(anomaly_score))
        results["seg_score"].append(
            anomaly_map.reshape(anomaly_map.shape[0], -1).max(dim=1).values
        )
        results["label"].append(batch["label"].detach().cpu())

        results["image_path"].extend(batch["image_path"])
        results["mask_path"].extend(batch["mask_path"])

    results["anomaly_map"] = torch.cat(results["anomaly_map"])
    results["score"] = torch.cat(results["score"])
    results["seg_score"] = torch.cat(results["seg_score"])
    results["gt_mask"] = torch.cat(results["gt_mask"])
    results["label"] = torch.cat(results["label"])

    
    results_dict = {}
    results_dict["anomaly_map_min"] = results["anomaly_map"].flatten().min().item()
    results_dict["anomaly_map_max"] = results["anomaly_map"].flatten().max().item()
    results_dict["score_min"] = results["score"].min().item()
    results_dict["score_max"] = results["score"].max().item()
    results_dict["seg_score_min"] = results["seg_score"].min().item()
    results_dict["seg_score_max"] = results["seg_score"].max().item()

    # normalize
    if normalize:
        results["anomaly_map"] = (
            results["anomaly_map"] - results["anomaly_map"].flatten().min()
        ) / (
            results["anomaly_map"].flatten().max()
            - results["anomaly_map"].flatten().min()
        )
        results["score"] = (results["score"] - results["score"].min()) / (
            results["score"].max() - results["score"].min()
        )
        results["seg_score"] = (results["seg_score"] - results["seg_score"].min()) / (
            results["seg_score"].max() - results["seg_score"].min()
        )

    for name, metric in image_metrics.items():
        if "I-AUROC" in name:
            batch = SimpleNamespace(score=results["score"], label=results["label"])
            metric.update(batch)
        else:
            metric.update(results["score"], results["label"])
        results_dict[name] = metric.to(device).compute().item()
        metric.to("cpu")

    for name, metric in seg_image_metrics.items():
        if "I-AUROC" in name:
            batch = SimpleNamespace(score=results["seg_score"], label=results["label"])
            metric.update(batch)
        else:
            metric.update(results["seg_score"], results["label"])
        results_dict[name] = metric.to(device).compute().item()
        metric.to("cpu")

    for name, metric in pixel_metrics.items():
        try:
            # avoid nan in early stages
            am = results["anomaly_map"]
            am[am != am] = 0
            results["anomaly_map"] = am

            if "P-AUROC" in name or "AUPRO" in name:
                batch = SimpleNamespace(anomaly_map=results["anomaly_map"], gt_mask=results["gt_mask"].type(torch.float32))
                metric.update(batch)
            else:
                metric.update(results["anomaly_map"], results["gt_mask"].type(torch.float32))
            results_dict[name] = metric.to(device).compute().item()
        except RuntimeError:
            # AUPRO in some cases with early predictions crashes cuda, so just skip it in that case
            results_dict[name] = 0
        metric.to("cpu")

    for name, value in results_dict.items():
        print(f"{name}: {value} ", end="")
    print()

    if image_save_path:
        print("Visualizing")
        visualizer = Visualizer(image_save_path)
        visualizer.visualize(results)

    score_dict = {}
    if score_save_path:
        # save both segscore and score to json
        for img_path, score, seg_score, label in zip(
            results["image_path"],
            results["score"],
            results["seg_score"],
            results["label"],
        ):
            img_path = Path(img_path)

            anomaly_type = img_path.parent.name
            if anomaly_type not in score_dict:
                score_dict[anomaly_type] = {"good": {}, "bad": {}}

            # since some datasets (sensum) can have same names in bad and good
            if label == 1:
                kind = "bad"
            else:
                kind = "good"

            score_dict[anomaly_type][kind][img_path.stem] = {
                "score": score.item(),
                "seg_score": seg_score.item(),
            }

        score_save_path.mkdir(exist_ok=True, parents=True)
        with open(score_save_path / "scores.json", "w") as f:
            json.dump(score_dict, f)

    return results_dict


def train_and_eval(model, datamodule, config, device):
    if LOG_WANDB:
        os.environ["WANDB__SERVICE_WAIT"] = "300"
        wandb.init(project=config["wandb_project"], config=config, name=config["name"])

    image_metrics = {
        "I-AUROC": AUROC(fields=("score", "label")),
        "AP-det": AveragePrecision(num_classes=1),
    }
    pixel_metrics = {
        "P-AUROC": AUROC(fields=("anomaly_map", "gt_mask")),
        "AUPRO": AUPRO(fields=("anomaly_map", "gt_mask")),
        "AP-loc": AveragePrecision(num_classes=1),
    }

    train(
        config = config,
        model=model,
        epochs=config["epochs"],
        datamodule=datamodule,
        device=device,
        image_metrics=image_metrics,
        pixel_metrics=pixel_metrics,
        clip_grad=config["clip_grad"],
        eval_step_size=config["eval_step_size"],
        patience=config["patience"],  # Early stopping patience
    )
    if LOG_WANDB:
        wandb.finish()

    try:
        model.save_model(
            Path(config["results_save_path"])
            / config["setup_name"]
            / "checkpoints"
            / config["dataset"]
            / config["category"]
            / "last.pt"
        )
    except Exception as e:
        print("Error saving checkpoint" + str(e))

    results = test(
        model=model,
        datamodule=datamodule,
        device=device,
        image_metrics=image_metrics,
        pixel_metrics=pixel_metrics,
        normalize=True,
        image_save_path=Path(config["results_save_path"])
        / config["setup_name"]
        / "visual"
        / config["dataset"]
        / config["category"],
        score_save_path=Path(config["results_save_path"])
        / config["setup_name"]
        / "scores"
        / config["dataset"]
        / config["category"],
    )

    return results

def create_ground_truth(image_folder):
    image_paths = glob.glob(os.path.join(image_folder, "**/*.png"), recursive=True)
    image_paths = [path for path in image_paths if not path.endswith("_GT.png")]

    for image_path in image_paths:

        json_path = image_path.replace(".png", ".json")
        output_path = image_path.replace(".png", "_GT.png")

        img = cv2.imread(image_path)

        # Tạo ảnh Ground Truth nền đen
        ground_truth_image = np.zeros(img.shape[0:2], dtype=np.uint8) # Kích thước theo (height, width)

        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                polygon_data = json.load(f)

            # Giả định: polygon_data là một list các polygon, mỗi polygon là một list các điểm [x, y]
            shapes = polygon_data.get("shapes", []) # Thay "polygons" bằng key thực tế trong JSON của bạn
            polygons = []
            for shape in shapes:
                if shape['shape_type'] != 'polygon':
                    continue
                points = shape.get("points", [])

                # Chuyển đổi list điểm sang định dạng numpy array cho OpenCV
                polygons.append(np.array(points, np.int32))

            # Vẽ và điền đầy polygon lên ảnh Ground Truth
            cv2.fillPoly(ground_truth_image, polygons, 255) # Vẽ màu trắng (255)

        # Lưu ảnh Ground Truth
        cv2.imwrite(output_path, ground_truth_image)

def split_images(data_folder, train_ratio=0.8):
    """Chia ảnh trong mỗi Component vào thư mục train và test.

    Args:
        data_folder: Đường dẫn đến thư mục data.
        train_ratio: Tỷ lệ ảnh được chia vào thư mục train.
    """

    train_path = os.path.join(data_folder , "train/datasets/train")
    test_path = os.path.join(data_folder, "train/datasets/test")
    if os.path.exists(train_path):
        shutil.rmtree(train_path)
    if os.path.exists(test_path):
        shutil.rmtree(test_path)
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)

    gt_paths = glob.glob(os.path.join(data_folder, "**/*_GT.png"), recursive=True)
    random.shuffle(gt_paths)

    num_train = int(len(gt_paths) * train_ratio)
    train_images = gt_paths[:num_train]
    test_images = gt_paths[num_train:]

    # Di chuyển ảnh vào thư mục train và test
    for gt_path in train_images:
        image_path = gt_path.replace("_GT.png",".png")
        shutil.move(gt_path, train_path)
        shutil.copy(image_path, train_path)

    for gt_path in test_images:
        image_path = gt_path.replace("_GT.png",".png")
        shutil.move(gt_path, test_path)
        shutil.copy(image_path, test_path)

def copy_backbone():
    # File nguồn và đích
    source_file = f"{os.path.dirname(os.path.abspath(__file__))}\\wide_resnet50_2-95faca4d.pth"  # Đường dẫn file nguồn
    user_name = os.getlogin()  # Lấy tên người dùng hiện tại
    destination_dir = f"C:\\Users\\{user_name}\\.cache\\torch\\hub\\checkpoints"
    destination_file = os.path.join(destination_dir, os.path.basename(source_file))

    # Kiểm tra thư mục đích có tồn tại không, nếu không thì tạo
    if not os.path.exists(destination_dir):
        os.makedirs(destination_dir)

    # Kiểm tra file nguồn có tồn tại không
    if not os.path.exists(source_file):
        print(f"Source file {source_file} not exist!")
    else:
        try:
            # Sao chép file
            shutil.copy2(source_file, destination_file)
            print(f"Copied file to {destination_file}")
        except Exception as e:
            print(f"Error copy file: {e}")


def main_custom(device, config):
    config = copy.deepcopy(config)
    config["dataset"] = "custom"
    config["category"] = "custom"
    config["name"] = f"custom_{config['setup_name']}"

    results_writer = ResultsWriter(
        metrics=[
            "AP-det",
            "AP-loc",
            "P-AUROC",
            "I-AUROC",
            "AUPRO",
            "seg-AP-det",
            "seg-I-AUROC",
        ]
    )

    seed_everything(config["seed"], workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model = SuperSimpleNet(image_size=config["image_size"], config=config)

    datamodule = Custom(
        root=Path(config["datasets_folder"]),
        image_size=config["image_size"],
        train_batch_size=config["batch"],
        eval_batch_size=config["batch"],
        num_workers=config["num_workers"],
        seed=config["seed"],
        flips=config["flips"],
    )
    datamodule.setup()

    results = train_and_eval(
        model=model, datamodule=datamodule, config=config, device=device
    )

    results_writer.add_result(
        category="ksdd2",
        last=results,
    )
    results_writer.save(
        Path(config["results_save_path"]) / config["setup_name"] / config["dataset"]
    )


def run_sup():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = {
        "wandb_project": args.wandb_project,
        "datasets_folder": Path(args.datasets_folder)/"train/datasets",
        "num_workers": args.num_workers,
        "setup_name": args.setup_name,
        "image_size": (args.image_size, args.image_size),
        "batch": args.batch,
        "epochs": args.epochs,
        "patience" : args.patience,
        "results_save_path": Path(args.datasets_folder)/"train",
        "flips": args.flips,
        "seed": 1992,
        # Các tham số mặc định khác
        "backbone": "wide_resnet50_2",
        "layers": ["layer2", "layer3"],
        "patch_size": 3,
        "noise": True,
        "perlin": True,
        "no_anomaly": "empty",
        "bad": True,
        "overlap": False,
        "noise_std": 0.015,
        "perlin_thr": 0.6,
        "seg_lr": 0.0002,
        "dec_lr": 0.0002,
        "adapt_lr": 0.0001,
        "gamma": 0.4,
        "stop_grad": False,
        "clip_grad": True,
        "eval_step_size": 1,
    }
    print(device, config)
    copy_backbone()
    print("Copied backbone")
    create_ground_truth(args.datasets_folder)
    print("Created Ground Truth")
    split_images(args.datasets_folder, 0.8)
    print("Splited dataset into train and test")
    main_custom(device=device, config=config)


def main():
    run_sup()


if __name__ == "__main__":
    main()
