import copy
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THIRD_PARTY = os.path.join(ROOT, "third_party")
DATA_DIR = os.environ.get("TRAJ_DATA_DIR", os.path.join(ROOT, "data"))

MAIN_METHODS = ["ours_lite_sg", "kernelshap", "lime", "xai4traj", "timing", "timing_signed", "contralsp", "ace"]
GT_DATASETS = ["synth_W2", "synth_W3", "geo_W2"]
REAL_DATASETS = ["mnist_stroke", "hurdat2", "cma_bst", "geolife"]

BASE = {
    "L": 48,
    "J": 8,
    "min_points": 10,
    "subsample_seed": 12345,
    "real_candidates": ["mnist_stroke", "uci_characters", "hurdat2", "cma_bst", "geolife"],
    "synthetic_base": "mnist_stroke",
    "synthetic_worlds": ["synth_W0", "synth_W1", "synth_W2", "synth_W3", "synth_W4"],
    "semi_base": "geolife",
    "semi_worlds": ["synth_W2"],
    "scale": {"mnist_stroke": "rms", "uci_characters": "rms", "hurdat2": "none", "cma_bst": "none", "geolife": "none"},
    "synth": {"w_new": 8, "amp_new": 0.40, "w_H": 12, "r_H": 0.18, "p_corr": 0.85, "k_H": 2.0,
              "w_speed": 12, "amp_speed": 0.6, "xor_min_gap": 12},
    "reliance_gate": 0.75,
    "invisible_auc_max": 0.60,
    "blackboxes": ["gru", "cnn1d", "transformer", "trajformer", "minirocket"],
    "seeds": [9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
    "run_datasets": ["synth_W0", "synth_W2", "synth_W3", "synth_W4", "geo_W2",
                     "mnist_stroke", "hurdat2", "cma_bst", "geolife"],
    "amp_sweep": [0.10, 0.20, 0.30, 0.50],
    "J_sweep": [6, 12],
    "sweep_blackboxes": ["gru", "cnn1d", "transformer"],
    "sweep_explainers": ["ours_lite_sg", "kernelshap", "lime"],
    "split": {"T": 0.35, "C": 0.35, "E": 0.30, "val_in_T": 0.15},
    "tier": "B2",
    "train": {"lr_grid": [1e-3, 3e-4], "wd": 1e-4, "batch": 64, "max_epochs": 150, "patience": 20,
              "min_epochs": 40, "d_model": 64},
    "minirocket_features": 10000,
    "match": {"topk": 6, "caliper_seq": [0.2, 0.15, 0.1, 0.05], "caliper_all": 0.5},
    "alpha": 0.05,
    "smd_max": 0.10,
    "min_pairs": 30,
    "include_factor": 1.5,
    "max_n": 8000,
    "max_n_real": 20000,
    "bootstrap": 2000,
    "n_explain": 60,
    "n_viz_pairs": 3,
    "shap_nsamples": 512,
    "lime_nsamples": 512,
    "lowbudget_nsamples": 27,
    "xai4traj_sigma": 0.1,
    "ours": {"shift_weight": 0.5, "keep_weight": 0.25, "mhat_aug": False},
    "mhat_smooth_sigma": 0.4,
    "mhat_smooth_K": 16,
    "mhat_aug_n": 1500,
    "greedy_weight": 0.5,
    "greedy_K": 3,
    "timing": {"n_samples": 50, "num_segments": 5, "min_seg_len": 1, "max_seg_len": 24, "batch": 32},
    "contralsp": {"max_epochs": 500, "lambda_1": 0.001, "lambda_2": 0.01, "lr": 0.01, "sigma": 0.5},
    "ace": {"n_pool": 150, "n_concepts": 25, "min_frac": 0.05},
    "explainers": ["ours_lite_sg", "ours_v18", "kernelshap", "lime", "xai4traj", "timing", "timing_signed", "contralsp", "ace", "ace_global",
                   "ours_lite_sgg", "ours_lite_ck", "ours_noresid", "ours_removal", "ours_lite_sg_raw",
                   "ours_lite_sg_res", "kernelshap_resid", "lime_resid", "kernelshap_resid_b27", "lime_resid_b27",
                   "kernelshap_lowbudget", "lime_lowbudget", "ours_nosmooth", "ours_mhat_ridge", "ours_mhat_shallow",
                   "ours_mhat_c25", "ours_mhat_c10"],
    "vocab_controls": ["B2o", "B2m"],
    "concept_loop": True,
    "concept": {"window_factors": [1.5], "templates": ["cosine"], "interaction": False, "min_gap": 0.05,
                "min_delta_B": 0.01},
    "sensitivity": {"shift_weight": [0.25, 1.0], "keep_weight": [0.0, 0.5], "mhat_smooth_sigma": [0.2, 0.8]},
    "randomization": {"methods": ["ours_lite_sg", "kernelshap", "lime", "timing_signed"], "n_pairs": 15},
    "robustness": {"methods": ["ours_lite_sg", "kernelshap", "lime", "timing_signed"], "n_pairs": 15, "noise": 0.02},
    "curve_methods": MAIN_METHODS + ["ours_v18"],
    "fid": {"K": 3, "noise_sd": 0.10, "draws": 3},
    "dev": {
        "seeds": [0, 1, 2],
        "datasets": ["synth_W2", "synth_W3", "geo_W2"],
        "candidates": {
            "ours_lite_sg": {"shift_weight": 0.5, "keep_weight": 0.25, "mhat_aug": False},
            "ours_sens_wk0": {"shift_weight": 0.5, "keep_weight": 0.0, "mhat_aug": False},
            "ours_sens_ws1": {"shift_weight": 1.0, "keep_weight": 0.25, "mhat_aug": False},
            "ours_pam": {"shift_weight": 0.5, "keep_weight": 0.25, "mhat_aug": True},
            "ours_pam_wk0": {"shift_weight": 0.5, "keep_weight": 0.0, "mhat_aug": True},
        },
        "select_metrics": ["AUPRC_norm", "BH_AUC_norm", "AOPC_comp_resid_norm"],
        "select_min_gain": 0.01,
        "select_alpha": 0.05,
        "contralsp_grid": [0.0, 0.001, 0.01],
        "ace_grid": [10, 25, 50],
    },
    "rank_cells": {
        "gt_metrics": [["AUPRC_norm", 1], ["BH_AUC_norm", 1], ["RMA_new", 1], ["AOPC_comp_resid_norm", 1],
                       ["AOPC_comp_norm", 1]],
        "real_metrics": [["AOPC_comp_resid_norm", 1], ["AOPC_comp_norm", 1]],
    },
}

SMOKE = {
    "seeds": [0],
    "max_n": 900,
    "max_n_real": 900,
    "real_candidates": ["mnist_stroke", "hurdat2"],
    "run_datasets": ["synth_W2", "geo_W2", "hurdat2"],
    "blackboxes": ["gru", "minirocket"],
    "amp_sweep": [0.2],
    "J_sweep": [6],
    "sweep_blackboxes": ["gru"],
    "train": {"lr_grid": [1e-3], "wd": 1e-4, "batch": 64, "max_epochs": 12, "patience": 4, "min_epochs": 0,
              "d_model": 32},
    "minirocket_features": 2000,
    "n_explain": 6,
    "shap_nsamples": 128,
    "lime_nsamples": 128,
    "bootstrap": 300,
    "mhat_aug_n": 300,
    "timing": {"n_samples": 10, "num_segments": 5, "min_seg_len": 1, "max_seg_len": 24, "batch": 32},
    "contralsp": {"max_epochs": 20, "lambda_1": 0.001, "lambda_2": 0.01, "lr": 0.01, "sigma": 0.5},
    "ace": {"n_pool": 40, "n_concepts": 10, "min_frac": 0.05},
    "randomization": {"methods": ["ours_lite_sg", "kernelshap", "lime", "timing_signed"], "n_pairs": 4},
    "robustness": {"methods": ["ours_lite_sg", "kernelshap", "lime", "timing_signed"], "n_pairs": 4, "noise": 0.02},
    "dev": {"seeds": [0], "datasets": ["synth_W2", "geo_W2"]},
}


def merge(a, b):
    out = copy.deepcopy(a)
    for key, value in b.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def base_config(preset):
    cfg = copy.deepcopy(BASE)
    if preset == "smoke":
        cfg = merge(cfg, SMOKE)
    cfg["preset"] = preset
    return cfg


def stage_config(preset, stage, selection=None):
    cfg = base_config(preset)
    cfg["stage"] = stage
    if stage == "dev":
        dev = cfg["dev"]
        cfg["seeds"] = list(dev["seeds"])
        cfg["run_datasets"] = list(dev["datasets"])
        grid = [x for x in dev["contralsp_grid"] if x != cfg["contralsp"]["lambda_1"]]
        ace_grid = [k for k in dev["ace_grid"] if k != cfg["ace"]["n_concepts"]]
        cfg["explainers"] = (list(dev["candidates"]) + ["contralsp"] + ["contralsp_l%g" % x for x in grid] + ["ace"]
                             + ["ace_k%d" % k for k in ace_grid])
        cfg["amp_sweep"] = []
        cfg["J_sweep"] = []
        cfg["sensitivity"] = {}
        cfg["randomization"] = {}
        cfg["robustness"] = {}
        cfg["curve_methods"] = []
        cfg["vocab_controls"] = []
        cfg["concept_loop"] = False
        return cfg
    if stage != "final":
        raise ValueError(stage)
    if selection is None:
        selection = {"ours": "ours_lite_sg", "params": dict(cfg["ours"]), "contralsp_lambda_1": None}
    cfg["ours"] = dict(selection["params"])
    if selection.get("contralsp_lambda_1") is not None:
        cfg["contralsp"]["lambda_1"] = float(selection["contralsp_lambda_1"])
    if selection.get("ace_n_concepts") is not None:
        cfg["ace"]["n_concepts"] = int(selection["ace_n_concepts"])
    cfg["selection"] = selection
    return cfg


def stage_dir(preset, stage):
    name = "results" if preset == "full" else "results_" + preset
    root = os.environ.get("TRAJ_RESULTS_DIR", os.path.join(ROOT, name))
    return os.path.join(root, stage)


def selection_path(preset):
    return os.path.join(os.path.dirname(stage_dir(preset, "dev")), "selection.json")


def load_selection(preset):
    path = selection_path(preset)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def config_hash(cfg):
    text = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]
