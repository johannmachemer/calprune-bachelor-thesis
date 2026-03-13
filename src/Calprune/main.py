from pathlib import Path
from Calprune.losses import MSELogitsLoss
from Calprune.methods import MinAbsScore, MagnitudePrune, MaxScore, MinScore, RandomPrune
from Calprune.metrics import (
    ECE,
    Accuracy,
    FilterPruningRatio,
    LayerwiseFilterPruningRatio,
)
from Calprune.datasets import CUB200, CIFAR10, CIFAR100
from torch.nn import functional as F
from Calprune.Pruner import Pruner
from Calprune.Trainer import Trainer
from Calprune.models.ResNet import CUBResNet18
from Calprune.models.VGG import CUBVGG16, CifarVGG16
from Calprune.models.CifarResNet import CifarResNet18
from losses import SbEceLoss
import torch
import torch.multiprocessing as mp
import json
import time
import os
import copy
import re
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
import pandas as pd



def log_gpu_memory(note=""):
    allocated = torch.cuda.memory_allocated(device="cuda:1") / 1024**2
    reserved = torch.cuda.memory_reserved(device="cuda:1") / 1024**2
    print(f"[GPU Memory] {note} Allocated: {allocated:.1f} MB | Reserved: {reserved:.1f} MB")


def prune_and_safe(exp_name: str,
                       model: torch.nn.Module,
                       device: torch.device,
                       dataset,
                       iterations: int,
                       pruning_ratio_per_iteration,
                       ft_epochs,
                       ft_lr,
                       sb_bins,
                       sb_temp):

    print(f"\n=== Pruning & Saving: {exp_name} ===")
    log_gpu_memory()

    model.to("cpu")

    
    loader = dataset.get_eval_loader()
    ft_loader = dataset.get_train_loader()

    # experiment start time stamp
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    

    # Create results folder
    results_dir = f"results/{exp_name}"
    os.makedirs(results_dir, exist_ok=True)


    # --Max Score-- #

    print("Start pruning Max Score CE")
    max_score_CE = MaxScore(loader, ft_loader, pruning_loss_func=nn.CrossEntropyLoss())
    max_score_CE_model = copy.deepcopy(model)
    max_score_CE_pruner = Pruner(max_score_CE_model).to(device)
    max_score_CE_pruner.prune(max_score_CE, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration, ft_epochs=ft_epochs, ft_lr=ft_lr)
    max_score_CE_state_dicts = max_score_CE_pruner.get_state_dicts()

    for sd in max_score_CE_state_dicts: 
        for k,v in sd.items(): sd[k] = v.detach().cpu()

    max_score_CE_pruner.to("cpu")
    del max_score_CE_pruner
    del max_score_CE_model
    



    for i, state_dict in enumerate(max_score_CE_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_max_score_CE_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)

    print(f"Max Score CE: {len(max_score_CE_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    del max_score_CE_state_dicts


    log_gpu_memory()

    if device.type == "cuda":
        torch.cuda.empty_cache()


    print("Start pruning Max Score MSE")
    max_score_MSE = MaxScore(loader, ft_loader, pruning_loss_func=MSELogitsLoss())
    max_score_MSE_model = copy.deepcopy(model)
    max_score_MSE_pruner = Pruner(max_score_MSE_model).to(device)
    max_score_MSE_pruner.prune(max_score_MSE, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration, ft_epochs=ft_epochs, ft_lr=ft_lr)
    max_score_MSE_state_dicts = max_score_MSE_pruner.get_state_dicts()

    for sd in max_score_MSE_state_dicts:
        for k,v in sd.items(): sd[k] = v.detach().cpu()

    max_score_MSE_pruner.to("cpu")
    del max_score_MSE_pruner
    del max_score_MSE_model

    for i, state_dict in enumerate(max_score_MSE_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_max_score_MSE_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)

    

    print(f"Max Score MSE: {len(max_score_MSE_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    del max_score_MSE_state_dicts


    log_gpu_memory()

    if device.type == "cuda":
        torch.cuda.empty_cache()


    print("Start pruning Max Score SB")
    max_score_SB = MaxScore(loader, ft_loader, pruning_loss_func=SbEceLoss(sb_bins, sb_temp))
    max_score_SB_model = copy.deepcopy(model)
    max_score_SB_pruner = Pruner(max_score_SB_model).to(device)
    max_score_SB_pruner.prune(max_score_SB, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration,  ft_epochs=ft_epochs, ft_lr=ft_lr)
    max_score_SB_state_dicts = max_score_SB_pruner.get_state_dicts()

    for sd in max_score_SB_state_dicts:
        for k,v in sd.items(): sd[k] = v.detach().cpu()


    max_score_SB_pruner.to("cpu")
    del max_score_SB_pruner
    del max_score_SB_model

    for i, state_dict in enumerate(max_score_SB_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_max_score_SB_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)

    

    print(f"Max Score SB: {len(max_score_SB_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    del max_score_SB_state_dicts


    log_gpu_memory()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # # --Min Score-- #
    print("Start pruning Min Score CE")
    min_score_CE = MinScore(loader, ft_loader, pruning_loss_func=nn.CrossEntropyLoss())
    min_score_CE_model = copy.deepcopy(model)
    min_score_CE_pruner = Pruner(min_score_CE_model).to(device)
    min_score_CE_pruner.prune(min_score_CE, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration,  ft_epochs=ft_epochs, ft_lr=ft_lr)
    min_score_CE_state_dicts = min_score_CE_pruner.get_state_dicts()

    for sd in min_score_CE_state_dicts:
        for k,v in sd.items(): sd[k] = v.detach().cpu()

    min_score_CE_pruner.to("cpu")
    del min_score_CE_pruner
    del min_score_CE_model

    for i, state_dict in enumerate(min_score_CE_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_min_score_CE_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)

    

    print(f"Min Score CE: {len(min_score_CE_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    del min_score_CE_state_dicts


    log_gpu_memory()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # # --Min Score-- #
    print("Start pruning Min Score MSE")
    min_score_MSE = MinScore(loader, ft_loader, pruning_loss_func=MSELogitsLoss())
    min_score_MSE_model = copy.deepcopy(model)
    min_score_MSE_pruner = Pruner(min_score_MSE_model).to(device)
    min_score_MSE_pruner.prune(min_score_MSE, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration,  ft_epochs=ft_epochs, ft_lr=ft_lr)
    min_score_MSE_state_dicts = min_score_MSE_pruner.get_state_dicts()

    for sd in min_score_MSE_state_dicts:
        for k,v in sd.items(): sd[k] = v.detach().cpu()

    min_score_MSE_pruner.to("cpu")
    del min_score_MSE_pruner
    del min_score_MSE_model

    for i, state_dict in enumerate(min_score_MSE_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_min_score_MSE_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)

    

    print(f"Min Score MSE: {len(min_score_MSE_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    del min_score_MSE_state_dicts


    log_gpu_memory()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Start pruning Min Score SB")
    min_score_SB = MinScore(loader, ft_loader, pruning_loss_func=SbEceLoss(sb_bins, sb_temp))
    min_score_SB_model = copy.deepcopy(model)
    min_score_SB_pruner = Pruner(min_score_SB_model).to(device)
    min_score_SB_pruner.prune(min_score_SB, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration,  ft_epochs=ft_epochs, ft_lr=ft_lr)
    min_score_SB_state_dicts = min_score_SB_pruner.get_state_dicts()

    for sd in min_score_SB_state_dicts:
        for k,v in sd.items(): sd[k] = v.detach().cpu()

    min_score_SB_pruner.to("cpu")
    del min_score_SB_pruner
    del min_score_SB_model

    for i, state_dict in enumerate(min_score_SB_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_min_score_SB_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)

    

    print(f"Min Score SB: {len(min_score_SB_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    del min_score_SB_state_dicts


    log_gpu_memory()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # # --Min Abs Score-- #
    print("Start pruning Min Abs Score CE")
    min_abs_grad_CE = MinAbsScore(loader, ft_loader, pruning_loss_func=nn.CrossEntropyLoss())
    min_abs_grad_CE_model = copy.deepcopy(model)
    min_abs_grad_CE_pruner = Pruner(min_abs_grad_CE_model).to(device)
    min_abs_grad_CE_pruner.prune(min_abs_grad_CE, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration,  ft_epochs=ft_epochs, ft_lr=ft_lr)
    min_abs_grad_CE_state_dicts = min_abs_grad_CE_pruner.get_state_dicts()

    for sd in min_abs_grad_CE_state_dicts:
        for k,v in sd.items(): sd[k] = v.detach().cpu()

    min_abs_grad_CE_pruner.to("cpu")
    del min_abs_grad_CE_pruner
    del min_abs_grad_CE_model

    for i, state_dict in enumerate(min_abs_grad_CE_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_min_abs_score_CE_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)

    

    print(f"Min Abs Score CE: {len(min_abs_grad_CE_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    del min_abs_grad_CE_state_dicts


    log_gpu_memory()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Start pruning Min Abs Score MSE")
    min_abs_grad_MSE = MinAbsScore(loader, ft_loader, pruning_loss_func=MSELogitsLoss())
    min_abs_grad_MSE_model = copy.deepcopy(model)
    min_abs_grad_MSE_pruner = Pruner(min_abs_grad_MSE_model).to(device)
    min_abs_grad_MSE_pruner.prune(min_abs_grad_MSE, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration,  ft_epochs=ft_epochs, ft_lr=ft_lr)
    min_abs_grad_MSE_state_dicts = min_abs_grad_MSE_pruner.get_state_dicts()

    for sd in min_abs_grad_MSE_state_dicts:
        for k,v in sd.items(): sd[k] = v.detach().cpu()

    min_abs_grad_MSE_pruner.to("cpu")
    del min_abs_grad_MSE_pruner
    del min_abs_grad_MSE_model

    for i, state_dict in enumerate(min_abs_grad_MSE_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_min_abs_score_MSE_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)   

    print(f"Min Abs Score MSE: {len(min_abs_grad_MSE_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    del min_abs_grad_MSE_state_dicts


    log_gpu_memory()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Start pruning Min Abs Score SB")
    min_abs_grad_SB = MinAbsScore(loader, ft_loader, pruning_loss_func=SbEceLoss(sb_bins, sb_temp))
    min_abs_grad_SB_model = copy.deepcopy(model)
    min_abs_grad_SB_pruner = Pruner(min_abs_grad_SB_model).to(device)
    min_abs_grad_SB_pruner.prune(min_abs_grad_SB, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration,  ft_epochs=ft_epochs, ft_lr=ft_lr)
    min_abs_grad_SB_state_dicts = min_abs_grad_SB_pruner.get_state_dicts()

    for sd in min_abs_grad_SB_state_dicts:
        for k,v in sd.items(): sd[k] = v.detach().cpu()

    min_abs_grad_SB_pruner.to("cpu")
    del min_abs_grad_SB_pruner
    del min_abs_grad_SB_model

    for i, state_dict in enumerate(min_abs_grad_SB_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_min_abs_score_SB_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)

    print(f"Min Abs Score SB: {len(min_abs_grad_SB_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")

    del min_abs_grad_SB_state_dicts

    log_gpu_memory()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --Magnitude Pruning-- #
    print("Start pruning Magnitude (CE fine-tuning)")
    magnitude_model = copy.deepcopy(model)
    magnitude_method = MagnitudePrune(loader, ft_loader, pruning_type="structured")
    magnitude_pruner = Pruner(magnitude_model).to(device)
    magnitude_pruner.prune(magnitude_method, iterations=iterations,
                           pruning_ratio_per_iteration=pruning_ratio_per_iteration,
                           ft_epochs=ft_epochs, ft_lr=ft_lr)
    magnitude_state_dicts = magnitude_pruner.get_state_dicts()

    for sd in magnitude_state_dicts:
        for k,v in sd.items(): sd[k] = v.detach().cpu()

    magnitude_pruner.to("cpu")
    del magnitude_pruner
    del magnitude_model

    for i, state_dict in enumerate(magnitude_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_magnitude_prune_CE_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)

    print(f"Magnitude: {len(magnitude_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    del magnitude_state_dicts


    log_gpu_memory()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --Random Pruning-- #
    print("Start pruning Random (CE fine-tuning)")
    random_model = copy.deepcopy(model)
    random_method = RandomPrune(loader, ft_loader)
    random_pruner = Pruner(random_model).to(device)
    random_pruner.prune(
        random_method,
        iterations=iterations,
        pruning_ratio_per_iteration=pruning_ratio_per_iteration,
        ft_epochs=ft_epochs,
        ft_lr=ft_lr,
    )
    random_state_dicts = random_pruner.get_state_dicts()

    for sd in random_state_dicts:
        for k,v in sd.items(): sd[k] = v.detach().cpu()

    random_pruner.to("cpu")
    del random_pruner
    del random_model

    for i, state_dict in enumerate(random_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_random_prune_CE_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)

    print(f"Random: {len(random_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    del random_state_dicts


    log_gpu_memory()

    if device.type == "cuda":
        torch.cuda.empty_cache()


def prune_sb_temp_search(exp_name, model, device, dataset, iterations,
                         pruning_ratio_per_iteration, ft_epochs, ft_lr,
                         sb_bins, sb_temp):
    """Run MaxScore SB + MinScore SB + MinAbsScore SB with a given temperature.
    Saves with _SB_T{sb_temp}_ in the filename."""

    print(f"\n=== SB Temp Search: {exp_name} (T={sb_temp}) ===")

    model.to("cpu")

    loader = dataset.get_eval_loader()
    ft_loader = dataset.get_train_loader()

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    results_dir = f"results/{exp_name}"
    os.makedirs(results_dir, exist_ok=True)

    temp_tag = f"SB_T{sb_temp}"

    # # -- MaxScore SB --
    # print(f"Start pruning Max Score {temp_tag}")
    # max_score_SB = MaxScore(loader, ft_loader, pruning_loss_func=SbEceLoss(sb_bins, sb_temp))
    # max_score_SB_model = copy.deepcopy(model)
    # max_score_SB_pruner = Pruner(max_score_SB_model).to(device)
    # max_score_SB_pruner.prune(max_score_SB, iterations=iterations,
    #                           pruning_ratio_per_iteration=pruning_ratio_per_iteration,
    #                           ft_epochs=ft_epochs, ft_lr=ft_lr)
    # max_score_SB_state_dicts = max_score_SB_pruner.get_state_dicts()
    #
    # for sd in max_score_SB_state_dicts:
    #     for k, v in sd.items(): sd[k] = v.detach().cpu()
    #
    # max_score_SB_pruner.to("cpu")
    # del max_score_SB_pruner, max_score_SB_model
    #
    # for i, state_dict in enumerate(max_score_SB_state_dicts):
    #     path = os.path.join(results_dir, f"{exp_name}_max_score_{temp_tag}_iteration_{i}_{timestamp}.pth")
    #     torch.save(state_dict, path)
    #
    # print(f"Max Score {temp_tag}: {len(max_score_SB_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    # del max_score_SB_state_dicts
    #
    # if device.type == "cuda":
    #     torch.cuda.empty_cache()

    # # -- MinScore SB --
    # print(f"Start pruning Min Score {temp_tag}")
    # min_score_SB = MinScore(loader, ft_loader, pruning_loss_func=SbEceLoss(sb_bins, sb_temp))
    # min_score_SB_model = copy.deepcopy(model)
    # min_score_SB_pruner = Pruner(min_score_SB_model).to(device)
    # min_score_SB_pruner.prune(min_score_SB, iterations=iterations,
    #                           pruning_ratio_per_iteration=pruning_ratio_per_iteration,
    #                           ft_epochs=ft_epochs, ft_lr=ft_lr)
    # min_score_SB_state_dicts = min_score_SB_pruner.get_state_dicts()
    #
    # for sd in min_score_SB_state_dicts:
    #     for k, v in sd.items(): sd[k] = v.detach().cpu()
    #
    # min_score_SB_pruner.to("cpu")
    # del min_score_SB_pruner, min_score_SB_model
    #
    # for i, state_dict in enumerate(min_score_SB_state_dicts):
    #     path = os.path.join(results_dir, f"{exp_name}_min_score_{temp_tag}_iteration_{i}_{timestamp}.pth")
    #     torch.save(state_dict, path)
    #
    # print(f"Min Score {temp_tag}: {len(min_score_SB_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    # del min_score_SB_state_dicts
    #
    # if device.type == "cuda":
    #     torch.cuda.empty_cache()

    # -- MinAbsScore SB --
    print(f"Start pruning Min Abs Score {temp_tag}")
    min_abs_score_SB = MinAbsScore(loader, ft_loader, pruning_loss_func=SbEceLoss(sb_bins, sb_temp))
    min_abs_score_SB_model = copy.deepcopy(model)
    min_abs_score_SB_pruner = Pruner(min_abs_score_SB_model).to(device)
    min_abs_score_SB_pruner.prune(min_abs_score_SB, iterations=iterations,
                                  pruning_ratio_per_iteration=pruning_ratio_per_iteration,
                                  ft_epochs=ft_epochs, ft_lr=ft_lr)
    min_abs_score_SB_state_dicts = min_abs_score_SB_pruner.get_state_dicts()

    for sd in min_abs_score_SB_state_dicts:
        for k, v in sd.items(): sd[k] = v.detach().cpu()

    min_abs_score_SB_pruner.to("cpu")
    del min_abs_score_SB_pruner, min_abs_score_SB_model

    for i, state_dict in enumerate(min_abs_score_SB_state_dicts):
        path = os.path.join(results_dir, f"{exp_name}_min_abs_score_{temp_tag}_iteration_{i}_{timestamp}.pth")
        torch.save(state_dict, path)

    print(f"Min Abs Score {temp_tag}: {len(min_abs_score_SB_state_dicts)} state dicts saved in: {os.path.abspath(results_dir)}")
    del min_abs_score_SB_state_dicts

    if device.type == "cuda":
        torch.cuda.empty_cache()


def evaluate_sb_temp_results(exp_name, model_class, device, dataset, num_classes, sb_temp):
    """Evaluate checkpoints from SB temp search for a single experiment variant."""

    temp_tag = f"SB_T{sb_temp}"
    results_dir = f"results/{exp_name}"
    if not os.path.exists(results_dir):
        print(f"Results folder '{results_dir}' does not exist")
        return None

    pth_files = [f for f in os.listdir(results_dir)
                 if f.endswith(".pth") and f.startswith(exp_name + "_")]

    def _iter_no(fname):
        m = re.search(r'_iteration_(\d+)_', fname)
        return int(m.group(1)) if m else -1

    def _extract_timestamp(fname):
        m = re.search(r"_iteration_\d+_(\d{8}-\d{6})\.pth$", fname)
        return m.group(1) if m else ""

    patterns = {
        # f"max_score_{temp_tag}": rf"^{re.escape(exp_name)}_max_score_{re.escape(temp_tag)}_iteration_\d+_.*\.pth$",
        # f"min_score_{temp_tag}": rf"^{re.escape(exp_name)}_min_score_{re.escape(temp_tag)}_iteration_\d+_.*\.pth$",
        f"min_abs_score_{temp_tag}": rf"^{re.escape(exp_name)}_min_abs_score_{re.escape(temp_tag)}_iteration_\d+_.*\.pth$",
    }

    metrics = [Accuracy(), ECE(15), FilterPruningRatio(), LayerwiseFilterPruningRatio()]
    eval_loader = dataset.get_eval_loader()

    all_results = {
        "exp_name": exp_name,
        "sb_temp": sb_temp,
        "methods": {},
    }

    for method_name, pat in patterns.items():
        regex = re.compile(pat)
        matched = sorted([f for f in pth_files if regex.search(f)], key=_iter_no)
        print(f"  {method_name}: {len(matched)} files found")
        if not matched:
            continue

        by_timestamp = {}
        for fname in matched:
            ts = _extract_timestamp(fname)
            by_timestamp.setdefault(ts, []).append(fname)

        selected_ts = max(by_timestamp.keys()) if by_timestamp else ""
        files_for_run = sorted(by_timestamp.get(selected_ts, matched), key=_iter_no)

        bucket = {}
        for fname in files_for_run:
            iter_no = _iter_no(fname)
            fpath = os.path.join(results_dir, fname)
            print(f"    Evaluating {method_name} iteration {iter_no}: {fname}")
            model = model_class(num_classes=num_classes).to(device)
            state = torch.load(fpath, map_location=device)
            model.load_state_dict(state)
            model.eval()
            trainer = Trainer(model=model, loss_fn=F.cross_entropy).to(device=device)
            results = trainer.evaluate(loader=eval_loader, metrics=metrics)
            del model, trainer
            if device.type == "cuda":
                torch.cuda.empty_cache()
            bucket[str(iter_no)] = {"filename": fname, "results": results}

        all_results["methods"][method_name] = bucket

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    json_filename = f"{exp_name}_temp_search_{temp_tag}_{timestamp}.json"
    json_filepath = os.path.join(results_dir, json_filename)
    with open(json_filepath, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Temp search eval saved: {os.path.abspath(json_filepath)}")
    return json_filepath


def run_temp_search_on_gpu(gpu_id, sb_temp, sb_bins=15, iterations=20, pruning_ratio_per_iteration=0.075):
    """Worker: run all 6 experiments for one temperature on one GPU."""
    device = torch.device(f"cuda:{gpu_id}")
    print(f"[GPU {gpu_id}] Starting SB temp search with T={sb_temp}, bins={sb_bins}, "
          f"iters={iterations}, prune_ratio={pruning_ratio_per_iteration}")

    experiments = [
        ("CUB200_ResNet18",   CUBResNet18,   CUB200(batch_size=256),   200),
        ("CUB200_VGG16",      CUBVGG16,      CUB200(batch_size=256),   200),
        ("CIFAR10_ResNet18",  CifarResNet18, CIFAR10(batch_size=256),  10),
        ("CIFAR10_VGG16",     CifarVGG16,    CIFAR10(batch_size=256),  10),
        ("CIFAR100_ResNet18", CifarResNet18, CIFAR100(batch_size=256), 100),
        ("CIFAR100_VGG16",    CifarVGG16,    CIFAR100(batch_size=256), 100),
    ]

    ft_epochs = 1
    ft_lr = 0.01
    jitter_eps = 0.1

    for exp_name, model_class, dataset, num_classes in experiments:
        print(f"[GPU {gpu_id}] Experiment: {exp_name}")
        model = model_class(pretrained=True, index=0, num_classes=num_classes)

        jittered = copy.deepcopy(model)
        jitter_weights(jittered, eps=jitter_eps)
        prune_sb_temp_search(
            f"{exp_name}_a", jittered, device, dataset,
            iterations=iterations,
            pruning_ratio_per_iteration=pruning_ratio_per_iteration,
            ft_epochs=ft_epochs, ft_lr=ft_lr,
            sb_bins=sb_bins, sb_temp=sb_temp,
        )
        del jittered
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Evaluate the pruned checkpoints
        print(f"[GPU {gpu_id}] Evaluating {exp_name}_a with T={sb_temp}")
        evaluate_sb_temp_results(
            f"{exp_name}_a", model_class, device, dataset, num_classes, sb_temp,
        )

        del model

    print(f"[GPU {gpu_id}] Done with T={sb_temp}")


def load_evaluate_and_save_exp_results(exp_name: str,
                     model_class,
                     device: torch.device,
                     dataset,
                     metrics: list,
                     iterations: int,
                    pruning_ratio_per_iteration,
                    ft_epochs,
                    ft_lr,
                    sb_bins,
                    sb_temp,
                    jitter_eps,
                    num_classes):
    

    """
    Erwartete Dateinamen (analog zu deinem Save-Code):
      {exp_name}_max_score_CE_iteration_{i}_{timestamp}.pth
      {exp_name}_max_score_MSE_iteration_{i}_{timestamp}.pth
      {exp_name}_max_score_SB_iteration_{i}_{timestamp}.pth
      {exp_name}_min_score_CE_iteration_{i}_{timestamp}.pth
      {exp_name}_min_score_MSE_iteration_{i}_{timestamp}.pth
      {exp_name}_min_score_SB_iteration_{i}_{timestamp}.pth
      {exp_name}_min_abs_score_CE_iteration_{i}_{timestamp}.pth
      {exp_name}_min_abs_score_MSE_iteration_{i}_{timestamp}.pth
      {exp_name}_min_abs_score_SB_iteration_{i}_{timestamp}.pth
      {exp_name}_magnitude_prune_CE_iteration_{i}_{timestamp}.pth
      {exp_name}_random_prune_CE_iteration_{i}_{timestamp}.pth
    """
    metrics = list(metrics or [])

    def _iter_no(fname: str) -> int:
        m = re.search(r'_iteration_(\d+)_', fname)
        return int(m.group(1)) if m else -1

    def _list_matching(pattern: str, files: list) -> list:
        r = re.compile(pattern)
        return sorted([f for f in files if r.search(f)], key=_iter_no)

    def _extract_timestamp(fname: str) -> str:
        m = re.search(r"_iteration_\d+_(\d{8}-\d{6})\.pth$", fname)
        return m.group(1) if m else ""

    results_dir = f"results/{exp_name}"
    if not os.path.exists(results_dir):
        print(f"Results folder '{results_dir}' does not exist")
        return None

    eval_loader = dataset.get_eval_loader()

    all_results = {
        "exp_name": exp_name,
        "exp_setup": {
            "model": getattr(model_class, "__name__", str(model_class)),
            "dataset": dataset.__class__.__name__,
            "metrics": [metric.__class__.__name__ for metric in metrics],
            "iterations": iterations,
            "pruning_ratio_per_iteration": pruning_ratio_per_iteration,
            "ft_epochs": ft_epochs,
            "ft_lr": ft_lr,
            "sb_ece_buckets": sb_bins,
            "sb_ece_temp": sb_temp,
            "jitter_eps": jitter_eps,
            "num_classes": num_classes
        },
        "max_score_results": {"CE": {}, "MSE": {}, "SB_ECE": {}},
        "min_score_results": {"CE": {}, "MSE": {}, "SB_ECE": {}},
        "min_abs_grad_results":   {"CE": {}, "MSE": {}, "SB_ECE": {}},
        "magnitude_prune_results": {"results": {}},
        "random_prune_results": {"results": {}},
    }

    pth_files = [f for f in os.listdir(results_dir) if f.endswith(".pth") and f.startswith(exp_name + "_")]
    if not pth_files:
        print(f"Keine .pth-Dateien für '{exp_name}' in {results_dir} gefunden.")
        return None

    patterns = {
        ("max_score", "CE"):      rf"^{re.escape(exp_name)}_max_score_CE_iteration_\d+_.*\.pth$",
        ("max_score", "MSE"):     rf"^{re.escape(exp_name)}_max_score_MSE_iteration_\d+_.*\.pth$",
        ("max_score", "SB_ECE"):  rf"^{re.escape(exp_name)}_max_score_SB_iteration_\d+_.*\.pth$",
        ("min_score", "CE"):      rf"^{re.escape(exp_name)}_min_score_CE_iteration_\d+_.*\.pth$",
        ("min_score", "MSE"):     rf"^{re.escape(exp_name)}_min_score_MSE_iteration_\d+_.*\.pth$",
        ("min_score", "SB_ECE"):  rf"^{re.escape(exp_name)}_min_score_SB_iteration_\d+_.*\.pth$",
        ("min_abs_grad",   "CE"):       rf"^{re.escape(exp_name)}_min_abs_score_CE_iteration_\d+_.*\.pth$",
        ("min_abs_grad",   "MSE"):      rf"^{re.escape(exp_name)}_min_abs_score_MSE_iteration_\d+_.*\.pth$",
        ("min_abs_grad",   "SB_ECE"):   rf"^{re.escape(exp_name)}_min_abs_score_SB_iteration_\d+_.*\.pth$",
        ("magnitude_prune", "results"):      rf"^{re.escape(exp_name)}_magnitude_prune_CE_iteration_\d+_.*\.pth$",
        ("random_prune", "results"):         rf"^{re.escape(exp_name)}_random_prune_CE_iteration_\d+_.*\.pth$",
    }

    def _evaluate_checkpoint(checkpoint_path):
        model = model_class(num_classes = num_classes).to(device)
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state)
        model.eval()
        trainer = Trainer(model=model, loss_fn=F.cross_entropy).to(device=device)
        results = trainer.evaluate(loader=eval_loader, metrics=metrics)
        del model, trainer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return results

    for (variant, loss_label), pat in patterns.items():
        matched = _list_matching(pat, pth_files)
        print(f"{variant} / {loss_label}: {len(matched)} Dateien gefunden")
        variant_store = all_results.get(f"{variant}_results", {})
        if loss_label not in variant_store:
            continue
        bucket = variant_store[loss_label]
        if not matched:
            continue

        by_timestamp = {}
        for fname in matched:
            ts = _extract_timestamp(fname)
            by_timestamp.setdefault(ts, []).append(fname)

        selected_ts = max(by_timestamp.keys()) if by_timestamp else ""
        if selected_ts:
            print(f"  Verwende Timestamp {selected_ts} für {variant} / {loss_label}")
        files_for_run = sorted(by_timestamp.get(selected_ts, matched), key=_iter_no)

        for fname in files_for_run:
            iter_no = _iter_no(fname)
            fpath = os.path.join(results_dir, fname)
            print(f"  Evaluiere {variant} {loss_label} iteration {iter_no}: {fname}")
            results = _evaluate_checkpoint(fpath)
            
            bucket[str(iter_no)] = {
                "filename": fname,
                "results": results,
            }

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    json_filename = f"{exp_name}_evaluation_results_{timestamp}.json"
    json_filepath = os.path.join(results_dir, json_filename)
    with open(json_filepath, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nEvaluation results saved in: {os.path.abspath(json_filepath)}")
    return json_filepath



def jitter_weights(model, eps=0.02):
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad and p.dim() > 1:
                std = p.std().clamp_min(1e-8)
                noise = eps * std * torch.randn_like(p)
                p.add_(noise)


def compute_std(paths, out_dir, filters):

    def load_jsons(paths):
        files = []
        for p in paths:
            p = Path(p)
            if p.is_dir():
                files += list(p.glob("*.json"))
            else:
                files += list(p.parent.glob(p.name)) if any(c in p.name for c in "*?[]") else [p]
        return [json.loads(Path(f).read_text()) for f in files if Path(f).is_file()]
    
    def _rows_from_block(exp_name, variant_name, block, has_losses=True):
        """
        variant_name e.g. 'max_score', 'min_score', 'min_abs_grad', 'magnitude_prune', 'random_prune'
        has_losses: True for blocks with CE/MSE/SB_ECE, False for magnitude/random
        """
        rows = []
        if has_losses:
            for loss_name, iters in block.items():
                # loss_name: 'CE', 'MSE', 'SB_ECE'
                for iter_k, rec in iters.items():
                    res = rec["results"]
                    rows.append({
                        "exp_name": exp_name,
                        "variant": variant_name,
                        "loss": loss_name,
                        "iteration": int(iter_k),
                        "Accuracy": res.get("Accuracy", np.nan),
                        "ECE": res.get("ECE", np.nan),
                        "FilterPruningRatio": res.get("FilterPruningRatio", np.nan),
                    })
        else:
            # magnitude/random structure: block["results"][iter]
            for iter_k, rec in block["results"].items():
                res = rec["results"]
                rows.append({
                    "exp_name": exp_name,
                    "variant": variant_name,
                    "loss": "-",
                    "iteration": int(iter_k),
                    "Accuracy": res.get("Accuracy", np.nan),
                    "ECE": res.get("ECE", np.nan),
                    "FilterPruningRatio": res.get("FilterPruningRatio", np.nan),
                })
        return rows


    def flatten_experiment(js):
        exp = js
        exp_name = exp.get("exp_name", "unknown")
        rows = []

        for vname_json_key, has_losses in [
            # Blocks with loss
            ("max_score_results", True),
            ("min_score_results", True),
            ("min_abs_grad_results", True),
            # Blocks without loss
            ("magnitude_prune_results", False),
            ("random_prune_results", False),
        ]:
            block = exp.get(vname_json_key)
            if not block:
                continue
            pretty = {
                "max_score_results": "MaxScore",
                "min_score_results": "MinScore",
                "min_abs_grad_results": "MinAbsScore",
                "magnitude_prune_results": "Magnitude",
                "random_prune_results": "Random",
            }[vname_json_key]
            rows += _rows_from_block(exp_name, pretty, block, has_losses=has_losses)
        return rows


    json_objs = load_jsons(paths)

    all_rows = []
    for js in json_objs:
        all_rows.extend(flatten_experiment(js))

    df = pd.DataFrame(all_rows)
    for variant in filters:
        df = df.drop(df.index[df["variant"] == variant])


    metrics = ["Accuracy", "ECE", "FilterPruningRatio"]

    for col in metrics:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    pieces = []
    for m in metrics:
        grp = df.groupby(["variant", "loss", "iteration"])[m].agg(mean="mean", std="std", count="count")
        # relative Std in %
        grp["rel_std_%"] = (grp["std"] / grp["mean"].abs()) * 100.0
        grp["metric"] = m
        pieces.append(grp.reset_index())
    df_stats = pd.concat(pieces, ignore_index=True)
    df_stats = df_stats.sort_values(["variant", "loss", "metric", "iteration"]).reset_index(drop=True)
    return df, df_stats

    

def save_df_plot(df, y_label: str, out_path: str):

    plot_df = df.dropna(subset=["FilterPruningRatio", y_label])
    if plot_df.empty:
        print("Keine gültigen Datenpunkte für den Plot (NaN in FilterPruningRatio oder ECE).")
        print("No valid datapoint for this plot (NaN in FilterPruningRatio or ECE).")
    else:
        if y_label == "ECE":
            aggregated = (
                plot_df.groupby(["variant", "loss", "iteration"], as_index=False)
                .agg(
                    FilterPruningRatio=("FilterPruningRatio", "mean"),
                    ECE=(y_label, "mean"),
                    ECE_std=(y_label, "std"),
                    runs=(y_label, "size"),
                )
            )
            aggregated["ECE_std"] = aggregated["ECE_std"].fillna(0.0)
        else:
            aggregated = (
                plot_df.groupby(["variant", "loss", "iteration"], as_index=False)
                .agg(
                    FilterPruningRatio=("FilterPruningRatio", "mean"),
                    Accuracy=(y_label, "mean"),
                    Accuracy_std=(y_label, "std"),
                    runs=(y_label, "size"),
                )
            )
            aggregated["Accuracy_std"] = aggregated["Accuracy_std"].fillna(0.0)

        fig, ax = plt.subplots(figsize=(9, 5))
        for (variant_name, loss_name), group in aggregated.groupby(["variant", "loss"]):
            ordered = group.sort_values("iteration")
            if ordered.empty:
                continue
            label = f"{variant_name} | {loss_name}"
            ax.plot(
                ordered["FilterPruningRatio"].to_numpy(),
                ordered[y_label].to_numpy(),
                marker="o",
                linewidth=1.6,
                markersize=4.5,
                label=label,
            )
            if ordered["runs"].max() > 1 and ordered[f"{y_label}_std"].gt(0).any():
                x_vals = ordered["FilterPruningRatio"].to_numpy()
                y_vals = ordered[y_label].to_numpy()
                y_std = ordered[f"{y_label}_std"].to_numpy()
                ax.fill_between(
                    x_vals,
                    y_vals - y_std,
                    y_vals + y_std,
                    alpha=0.15,
                    linewidth=0,
                )

        ax.set_xlabel("FilterPruningRatio")
        ax.set_ylabel(y_label)
        ax.set_title(f"{y_label} über FilterPruningRatio pro Variant/Loss")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        ax.legend(title="Variant | Loss", fontsize=8, title_fontsize=9, loc="best")

        plot_path = out_path
        fig.savefig(plot_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Plot gespeichert unter: {plot_path}")


def transfer_learning_example(device):
    # === Transfer Learning Example === ###

    model_class = CUBResNet18
    num_classes = 200


    dataset = CUB200(batch_size=256)

    model = model_class(pretrained=True, index = 0, num_classes=num_classes).to(device)

    trainer = Trainer(model=model, loss_fn= F.cross_entropy).to(device=device)  

    trainer.transfer_learning(dataset, epochs = 20, num_classes=200)

    torch.save(model.state_dict(), "ResNet18_CUB.pth")

def run_pruning_experiment(exp_name, model_class, dataset, num_classes, device,
                           iterations=20, pruning_ratio_per_iteration=0.075,
                           ft_epochs=1, ft_lr=0.01, sb_bins=15, sb_temp=0.01,
                           jitter_eps=0.1):

    print(f"\n{'='*60}")
    print(f"  Starting experiment: {exp_name}")
    print(f"  Model: {getattr(model_class, '__name__', str(model_class))}")
    print(f"  Dataset: {dataset.__class__.__name__}, num_classes: {num_classes}")
    print(f"{'='*60}\n")

    model = model_class(pretrained=True, index=0, num_classes=num_classes).to(device)

    acc = Accuracy().to(device)
    ece = ECE(15).to(device)
    fpr = FilterPruningRatio().to(device)

    acc_before = acc.calculate(model, dataset.get_eval_loader())
    ece_before = ece.calculate(model, dataset.get_eval_loader())
    fpr_before = fpr.calculate(model, None)
    print(f"[{exp_name}] ECE before: ", ece_before)
    print(f"[{exp_name}] Acc before: ", acc_before)
    print(f"[{exp_name}] FPR before: ", fpr_before)

    model_a = copy.deepcopy(model)
    jitter_weights(model_a, eps=jitter_eps)
    model_a.to(device)
    model_a.eval()
    acc_modela = acc.calculate(model_a, dataset.get_eval_loader())
    print(f"[{exp_name}] Acc model a: ", acc_modela)

    model_b = copy.deepcopy(model)
    jitter_weights(model_b, eps=jitter_eps)
    model_b.to(device)
    model_b.eval()
    acc_modelb = acc.calculate(model_b, dataset.get_eval_loader())
    print(f"[{exp_name}] Acc model b: ", acc_modelb)

    model_c = copy.deepcopy(model)
    jitter_weights(model_c, eps=jitter_eps)
    model_c.to(device)
    model_c.eval()
    acc_modelc = acc.calculate(model_c, dataset.get_eval_loader())
    print(f"[{exp_name}] Acc model c: ", acc_modelc)

    print(f"[{exp_name}] Pruning model A")
    prune_and_safe(f"{exp_name}_a", model_a, device, dataset, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration, ft_epochs=ft_epochs, ft_lr=ft_lr, sb_bins=sb_bins, sb_temp=sb_temp)

    print(f"[{exp_name}] Pruning model B")
    prune_and_safe(f"{exp_name}_b", model_b, device, dataset, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration, ft_epochs=ft_epochs, ft_lr=ft_lr, sb_bins=sb_bins, sb_temp=sb_temp)

    print(f"[{exp_name}] Pruning model C")
    prune_and_safe(f"{exp_name}_c", model_c, device, dataset, iterations=iterations, pruning_ratio_per_iteration=pruning_ratio_per_iteration, ft_epochs=ft_epochs, ft_lr=ft_lr, sb_bins=sb_bins, sb_temp=sb_temp)

    paths = []
    metrics = [Accuracy(), ECE(15), FilterPruningRatio(), LayerwiseFilterPruningRatio()]

    for suffix in ["_a", "_b", "_c"]:
        paths.append(load_evaluate_and_save_exp_results(
            f"{exp_name}{suffix}", model_class, device, dataset,
            metrics=metrics, iterations=iterations,
            pruning_ratio_per_iteration=pruning_ratio_per_iteration,
            ft_epochs=ft_epochs, ft_lr=ft_lr, sb_bins=sb_bins, sb_temp=sb_temp,
            jitter_eps=jitter_eps, num_classes=num_classes))

    print(f"\n[{exp_name}] Experiment complete.\n")
    return paths

def create_aggregated_plots_example(device, paths):
    # ==== Compute aggregated statistics and plots example ====

    df, df_stats = compute_std(
        paths,
        "results/agregated_all",
        filters=["MaxScore | CE", "MaxScore"]
    )

    y_label = "Accuracy"
    save_df_plot(df, y_label, "results/agregated_all/accuracy_over_fpr.png")
    y_label = "ECE"
    save_df_plot(df, y_label, "results/agregated_all/ece_over_fpr.png")


def main():
     # ==== Choose device ====
    device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ==== Transfer Learning (uncomment if needed) ==== #
    # transfer_learning_example(device)

    all_paths = {}

    # ==== CUB200 + ResNet18 ==== #
    all_paths["CUB200_ResNet18"] = run_pruning_experiment(
        "CUB200_ResNet18", CUBResNet18, CUB200(batch_size=256), 200, device)

    # ==== CUB200 + VGG16 ==== #
    all_paths["CUB200_VGG16"] = run_pruning_experiment(
        "CUB200_VGG16", CUBVGG16, CUB200(batch_size=256), 200, device)

    # ==== CIFAR10 + ResNet18 ==== #
    all_paths["CIFAR10_ResNet18"] = run_pruning_experiment(
        "CIFAR10_ResNet18", CifarResNet18, CIFAR10(batch_size=256), 10, device)

    # ==== CIFAR10 + VGG16 ==== #
    all_paths["CIFAR10_VGG16"] = run_pruning_experiment(
        "CIFAR10_VGG16", CifarVGG16, CIFAR10(batch_size=256), 10, device)

    # ==== CIFAR100 + ResNet18 ==== #
    all_paths["CIFAR100_ResNet18"] = run_pruning_experiment(
        "CIFAR100_ResNet18", CifarResNet18, CIFAR100(batch_size=256), 100, device)

    # ==== CIFAR100 + VGG16 ==== #
    all_paths["CIFAR100_VGG16"] = run_pruning_experiment(
        "CIFAR100_VGG16", CifarVGG16, CIFAR100(batch_size=256), 100, device)

    # ==== Compute aggregated statistics and plots for each experiment ==== #
    for name, paths in all_paths.items():
        out_dir = f"results/{name}_aggregated"
        os.makedirs(out_dir, exist_ok=True)
        df, df_stats = compute_std(paths, out_dir, filters=["MinAbsScore", "MinScore"])
        save_df_plot(df, "Accuracy", f"{out_dir}/accuracy_over_fpr.png")
        save_df_plot(df, "ECE", f"{out_dir}/ece_over_fpr.png")
    

    


def temp_search_main():
    """Run SB_ECE temp search sequentially on GPU 3."""
    # 30 bins, 7.5% pruning, 20 iterations (~80% FPR)
    # for temp in [0.00001, 0.0001]:
    #     print(f"\n{'='*60}")
    #     print(f"  Starting T={temp}, bins=30, 20 iters @ 7.5%")
    #     print(f"{'='*60}")
    #     run_temp_search_on_gpu(3, temp, sb_bins=30, iterations=20, pruning_ratio_per_iteration=0.075)

    # 15 bins, 3% pruning, 53 iterations (~80% FPR)
    for temp in [1e-05, 0.0001, 0.001, 0.1, 1.0, 10]:
        print(f"\n{'='*60}")
        print(f"  Starting T={temp}, bins=15, 53 iters @ 7.5%")
        print(f"{'='*60}")
        run_temp_search_on_gpu(3, temp, sb_bins=15, iterations=20, pruning_ratio_per_iteration=0.075)

    print("All temperature search runs finished.")


if __name__ == "__main__":
    main()
