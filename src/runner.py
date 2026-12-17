"""Bộ chạy thí nghiệm theo `ke_hoach_lan_chay.csv` (vai C).

Mỗi lượt chạy: huấn luyện (hoặc đánh giá) -> lưu kết quả vào results/<run_id>/ -> ghi MỘT dòng vào nhật ký bằng log_run.
Lượt đã có kết quả hợp lệ (status ok hoặc diverged) trong nhật ký sẽ bị BỎ QUA, nên chạy lại sau khi bị ngắt là an toàn.
Nhật ký chỉ được thêm dòng; nếu một run_id xuất hiện nhiều lần thì dòng cuối là kết quả mới nhất.

Lệnh (chạy ở gốc repo):
    python -m src.runner list  --experiment E1                       # xem kế hoạch và lượt nào đã xong
    python -m src.runner train --experiment E1 --model VAE --seeds 0,1,2 --data-dir <thư mục MNIST>
    python -m src.runner train --ids E1-AE-z2-s0,E1-VAE-z2-s0
    python -m src.runner eval  --experiment E1 --z 32                # FID, FD-MNIST, histogram nhãn từ checkpoint (E3)
    python -m src.runner eval  --experiment E4 --inception-weights <inception_v3_google-0cc3c7bd.pth>
    python -m src.runner e2                                          # bản đồ ẩn 2D + nội suy từ checkpoint của E1

Đã cài: E1, E4, E5, E6 (CelebA), E7 (bất thường, AUROC tính ngay sau khi huấn luyện), E8 (CVAE, CGAN) cho phần huấn luyện;
E2, E3 (đánh giá) và `eval` cho E1, E4, E5, E6, E8. E6 cần dataset CelebA gắn vào (`jessicali9530/celeba-dataset`) và chỉ có FID.

Chốt chặn: `--epochs` (rút ngắn) hoặc `--fake-data` KHÔNG được ghi vào nhật ký chính thức; phải kèm `--log <file khác>`.
Vì PDF chấm "số liệu không khớp nhật ký" như gian lận, nhật ký chính thức chỉ chứa kết quả của cấu hình đúng như kế hoạch.
"""
import argparse
import csv
import json
import os
import sys
import time
import traceback

import numpy as np

from src.data import ARCH_OF
from src.run_log import LOG_PATH, done_run_ids, log_run, read_log

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PLAN = os.path.join(ROOT, "ke_hoach_lan_chay.csv")
DEFAULT_RESULTS = os.path.join(ROOT, "results")
TRAIN_IMPLEMENTED = {"E1", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E15", "E17", "E18"}
EVAL_IMPLEMENTED = {"E1", "E4", "E5", "E6", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E15", "E17", "E18"}   # E7: AUROC lúc huấn luyện
WAVE2 = {"E10", "E11", "E12", "E13", "E14", "E15", "E17", "E18"}   # đợt 2: biến thể đọc bằng parse_variant, đo bằng evaluate_extended
MONITORED = {"E11", "E13", "E15", "E17"}                         # GAN được theo dõi trong lúc huấn luyện
# E16 không huấn luyện: lệnh `e16` đo nội suy trên checkpoint của E12 (AE, VAE) và E10 (beta = 4).
CKPT_EPOCHS = (1, 5, 10, 20, 30)


def eval_checkpoints(row: dict, results: str) -> list:
    """[(hậu tố run_id, đường dẫn checkpoint)] cần đo của một dòng kế hoạch. E12: theo mốc epoch; E14: theo mốc giây GPU."""
    d = os.path.join(results, row["run_id"])
    if row["experiment"] == "E12":
        return [(f"-ep{e:02d}", os.path.join(d, f"model_ep{e:02d}.pt")) for e in CKPT_EPOCHS]
    if row["experiment"] == "E14":
        from src.budget import budget_marks
        from src.hparams import parse_variant
        total = parse_variant(row["variant"]).get("budget", 200.0)
        return [(f"-b{int(m):03d}", os.path.join(d, f"model_b{int(m):03d}.pt")) for m in budget_marks(total)]
    return [("", os.path.join(d, "model.pt"))]


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ kế hoạch và chọn lượt
def read_plan(path: str) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def diverged_run_ids(path: str) -> set:
    """run_id có dòng cuối trong nhật ký là `diverged` (loss không hữu hạn): không đo được."""
    last = {}
    for r in read_log(path):
        last[r["run_id"]] = r["status"]
    return {k for k, s in last.items() if s == "diverged"}


def select_rows(plan: list, a) -> list:
    rows = plan
    if a.ids:
        want = [s for s in a.ids.split(",") if s]
        unknown = set(want) - {r["run_id"] for r in plan}
        if unknown:
            raise SystemExit(f"run_id không có trong kế hoạch: {sorted(unknown)}")
        rows = [r for r in plan if r["run_id"] in want]
    if a.experiment:
        rows = [r for r in rows if r["experiment"] == a.experiment]
    if a.model:
        rows = [r for r in rows if r["model"] == a.model]
    if a.variant:
        rows = [r for r in rows if r["variant"] == a.variant]
    if a.z:
        rows = [r for r in rows if r["latent_dim"] == str(a.z)]
    if a.seeds:
        seeds = {s for s in a.seeds.split(",")}
        rows = [r for r in rows if r["seed"] in seeds]
    if getattr(a, "nguoi", None):                         # E9: phần việc của từng người, ghi ở đầu cột ghi_chu
        rows = [r for r in rows if r.get("ghi_chu", "").split(";")[0].strip() == a.nguoi]
    return rows


def guard_official_log(a) -> None:
    """Không cho lượt chạy rút gọn/giả ghi vào nhật ký chính thức."""
    risky = a.epochs is not None or a.fake_data
    if risky and os.path.abspath(a.log) == os.path.abspath(LOG_PATH):
        raise SystemExit("Từ chối: --epochs hoặc --fake-data chỉ để chạy thử, không được ghi vào nhật ký chính thức. "
                         "Thêm --log <file khác>.csv (ví dụ /tmp/thu.csv).")


# ------------------------------------------------------------------ bối cảnh dùng chung
class Context:
    def __init__(self, a):
        from src.data import get_device
        self.a = a
        self.device = get_device(not a.cpu)
        self.log_path = a.log
        self.results = a.results
        self.cache = os.path.join(a.results, "_cache_fake" if a.fake_data else "_cache")   # dữ liệu giả không được lẫn vào bộ đệm thật
        self.kernel = a.kernel or os.environ.get("BTL_KERNEL", "")
        self._data = {}
        self.t0 = time.time()

    def data(self, name: str):
        from src.data import load_dataset
        if name not in self._data:
            self._data[name] = load_dataset(name, data_dir=self.a.data_dir, device=self.device, fake=self.a.fake_data)
            say(f"  dữ liệu {name}: {self._data[name].sizes()} trên {self.device}")
        return self._data[name]

    def out_of_time(self) -> bool:
        return bool(self.a.time_guard) and (time.time() - self.t0) > self.a.time_guard

    def classifier(self, dataset: str):
        from src.eval.classifier import load_or_train
        clf, info = load_or_train(os.path.join(self.cache, f"classifier_{dataset}.pt"), self.data(dataset), self.device, say)
        return clf, info


# ------------------------------------------------------------------ huấn luyện
def run_train_row(row: dict, ctx: Context) -> dict:
    """Huấn luyện một lượt theo dòng kế hoạch, trả về các trường để ghi nhật ký."""
    a = ctx.a
    rid, model, z = row["run_id"], row["model"], int(row["latent_dim"])
    seed, epochs = int(row["seed"]), (a.epochs if a.epochs is not None else int(row["epochs"]))
    data = ctx.data(row["dataset"])
    arch = ARCH_OF[row["dataset"]]
    out_dir = os.path.join(ctx.results, rid)
    cfg = {"variant": row["variant"], "plan_loai": row["loai"], "kaggle_kernel": ctx.kernel, "results_dir": f"results/{rid}", "arch": arch}
    extra = {}
    hp = {}
    if row["experiment"] == "E9" or row["experiment"] in WAVE2:   # biến thể đổi một thứ so với cấu hình gốc (src/hparams.py)
        from src.hparams import parse_variant
        hp = parse_variant(row["variant"])
        cfg["hparams"] = hp
        if hp.get("ep", int(row["epochs"])) != int(row["epochs"]) or hp.get("z", z) != z:
            raise ValueError(f"nhãn ep_/z_ trong biến thể {row['variant']!r} không khớp cột epochs/latent_dim của kế hoạch")
    heldout = row["experiment"] == "E7" or "heldout" in hp
    if model in ("AE", "VAE", "CVAE"):
        from src.ae_vae.train import train_ae_vae
        train_data = data
        if heldout:                                           # bỏ chữ số bị loại khỏi train, val và test-bình-thường
            from src.eval.anomaly import exclude_digit
            digit = hp["heldout"] if "heldout" in hp else int(row["variant"].split("_")[1])
            train_data = exclude_digit(data, digit)
            cfg["heldout_digit"] = digit
        bs, lr, beta = hp.get("bs", a.batch_size), hp.get("lr", a.lr or 1e-3), hp.get("beta", 1.0)
        res = train_ae_vae(model, z, seed, train_data, epochs=epochs, batch_size=bs, lr=lr, beta=beta, device=ctx.device,
                           out_dir=out_dir, log=say, arch=arch, optimizer=hp.get("opt", "adam"), beta1=hp.get("b1", 0.9),
                           weight_decay=hp.get("wd", 0.0), sched=hp.get("sched"), anneal_epochs=hp.get("anneal", 0),
                           free_bits=hp.get("fb", 0.0), ckpt_epochs=CKPT_EPOCHS if hp.get("ckpt") else (), budget_s=hp.get("budget", 0.0),
                           recon=hp.get("recon", "bce"))
        if "recon" in hp:
            cfg.update(recon=hp["recon"], sigma=res.get("sigma"))
        if res.get("budget_log"):
            cfg.update(budget_log=res["budget_log"], update_time_s=round(res["update_time_s"], 2))
        if row["experiment"] in WAVE2:
            cfg.update(anneal_epochs=hp.get("anneal", 0), free_bits=hp.get("fb", 0.0))
        if res["history"]:                                    # chỉ số trên tập KIỂM ĐỊNH ở epoch cuối, dùng để chọn siêu tham số
            last = res["history"][-1]
            cfg.update(val_mse=last["val_mse"], val_bce=last["val_bce"], val_kl=last["val_kl"],
                       val_neg_elbo=(last["val_bce"] + last["val_kl"]) if last["val_kl"] is not None else None)
        if heldout and res["status"] == "ok":
            from src.eval.anomaly import evaluate_anomaly
            an = evaluate_anomaly(os.path.join(out_dir, "model.pt"), data, digit, ctx.device)
            extra["auroc"] = an["auroc"]
            cfg.update({k: v for k, v in an.items() if k != "auroc"})
            say(f"  AUROC(MSE)={an['auroc']:.4f} AUROC(BCE)={an['auroc_bce']:.4f} (chữ số bị loại: {digit}; n bất thường {an['n_anomaly']})")
        m = res["metrics"]
        cfg.update(beta=beta, optimizer=hp.get("opt", "adam"), n_params=res["n_params"], epochs_done=res["epochs_done"],
                   sec_per_epoch=round(float(np.mean([h["sec"] for h in res["history"]])), 3) if res["history"] else None)
        return dict(experiment=row["experiment"], model=model, dataset=row["dataset"], latent_dim=z, seed=seed, epochs=epochs,
                    batch_size=bs, lr=lr, config_json=cfg, train_time_s=round(res["train_time_s"], 2),
                    recon_mse=m["recon_mse"], bce=m["bce"], kl="" if m["kl"] is None else m["kl"], active_units=m["active_units"],
                    status=res["status"], notes="" if res["status"] == "ok" else f"loss không hữu hạn sau {res['epochs_done']} epoch", **extra)
    if model in ("DCGAN", "CGAN"):
        from src.gan.train import train_dcgan
        wave2 = row["experiment"] in WAVE2
        variant = "baseline" if (row["experiment"] == "E9" or wave2) else (row["variant"] or "baseline")
        bs = hp.get("bs", a.batch_size)
        lr_g = hp.get("lrg", hp.get("lr", a.lr or 2e-4))
        lr_d = hp.get("lrd", hp.get("lr"))                    # None: giữ lr_d của biến thể (2e-4 ở baseline)
        monitor, snaps = None, None
        if row["experiment"] in MONITORED:
            from src.eval.fid import classifier_features
            from src.eval.metrics import real_stats_cached
            from src.eval.monitor import Monitor
            clf, _ = ctx.classifier(row["dataset"])
            real = real_stats_cached(row["dataset"], data.x_test, lambda x: classifier_features(clf, x),
                                     os.path.join(ctx.cache, f"real_clf_{row['dataset']}.npz"))
            monitor = Monitor(clf, real, z, ctx.device, n=1000 if hp.get("mon") else 2000, conditional=(model == "CGAN"))
            snaps = tuple(e for e in (1, 2, 3, 5, 10, 20, 30, 40, 50, 60) if e <= epochs)
        res = train_dcgan(variant, z, seed, data, epochs=epochs, batch_size=bs, lr_g=lr_g, beta1=hp.get("b1", 0.5),
                          device=ctx.device, out_dir=out_dir, log=say, arch=arch, conditional=(model == "CGAN"),
                          optimizer=hp.get("opt", "adam"), lr_d=lr_d, sched=hp.get("sched"),
                          g_loss=hp.get("gloss", "ns"), d_steps=hp.get("dsteps", 1),
                          use_bn=(bool(hp["bn"]) if "bn" in hp else None), r1_gamma=hp.get("r1"),
                          ckpt_epochs=CKPT_EPOCHS if hp.get("ckpt") else (), budget_s=hp.get("budget", 0.0),
                          monitor=monitor, monitor_every=hp.get("mon", 0), frame_every=500 if hp.get("mon") else 0,
                          d_width=hp.get("dw", 1.0), spectral=bool(hp.get("sn", 0)),
                          **({"snapshot_epochs": snaps} if snaps else {}))
        cfg.update(res["config"], **res.get("tail", {}))
        cfg.update(n_params_g=res["n_params_g"], n_params_d=res["n_params_d"], epochs_done=res["epochs_done"],
                   sec_per_epoch=round(float(np.mean([h["sec"] for h in res["history"]])), 3) if res["history"] else None)
        if res.get("budget_log"):
            cfg.update(budget_log=res["budget_log"], update_time_s=round(res["update_time_s"], 2))
        ep_mon = [m for m in res.get("monitor", []) if m["at"] == "epoch"]
        if ep_mon:                                            # tóm tắt theo dõi: đủ để xếp loại hỏng/không hỏng ngay từ nhật ký
            ent = [m["entropy_bits"] for m in ep_mon]
            fd = [m["fd_light"] for m in ep_mon]
            cfg.update(mon_last=ep_mon[-1], mon_min_entropy=min(ent), mon_min_entropy_epoch=ep_mon[ent.index(min(ent))]["epoch"],
                       mon_best_fd=min(fd), mon_best_fd_epoch=ep_mon[fd.index(min(fd))]["epoch"],
                       mon_min_classes=min(m["n_classes"] for m in ep_mon))
        return dict(experiment=row["experiment"], model=model, dataset=row["dataset"], latent_dim=z, seed=seed, epochs=epochs,
                    batch_size=bs, lr=lr_g, config_json=cfg, train_time_s=round(res["train_time_s"], 2),
                    loss_g_last="" if res["loss_g_last"] is None else res["loss_g_last"],
                    loss_d_last="" if res["loss_d_last"] is None else res["loss_d_last"],
                    status=res["status"], notes="" if res["status"] == "ok" else f"loss không hữu hạn sau {res['epochs_done']} epoch")
    raise NotImplementedError(f"mô hình {model} chưa cài")


def cmd_train(a) -> int:
    guard_official_log(a)
    plan = read_plan(a.plan)
    rows = select_rows(plan, a)
    bad = sorted({r["experiment"] for r in rows} - TRAIN_IMPLEMENTED)
    if bad:
        say(f"Các thí nghiệm {bad} CHƯA được cài đặt trong mã (đã cài: {sorted(TRAIN_IMPLEMENTED)}); bỏ qua chúng.")
        rows = [r for r in rows if r["experiment"] in TRAIN_IMPLEMENTED]
    done = done_run_ids(a.log)
    todo = [r for r in rows if a.force or r["run_id"] not in done]
    say(f"Kế hoạch: {len(rows)} lượt khớp bộ lọc, đã xong {len(rows) - len(todo)}, sẽ chạy {len(todo)}. Nhật ký: {a.log}")
    if a.dry_run:
        for r in todo:
            say("  -", r["run_id"])
        return 0
    ctx = Context(a)
    n_ok = 0
    for r in todo:
        if ctx.out_of_time():
            say(f"Hết ngân sách thời gian ({a.time_guard}s); các lượt còn lại CHƯA chạy, chạy lại lệnh này để tiếp tục.")
            break
        say(f"=== {r['run_id']}")
        try:
            fields = run_train_row(r, ctx)
        except Exception as e:                                   # ghi nhận lỗi chương trình, không dừng cả mẻ
            traceback.print_exc()
            log_run(path=a.log, run_id=r["run_id"], experiment=r["experiment"], model=r["model"], dataset=r["dataset"],
                    latent_dim=int(r["latent_dim"]), seed=int(r["seed"]), status="error", notes=repr(e)[:300],
                    config_json={"kaggle_kernel": ctx.kernel})
            if a.stop_on_error:
                return 1
            continue
        log_run(path=a.log, run_id=r["run_id"], **fields)
        n_ok += 1
    say(f"Xong: {n_ok}/{len(todo)} lượt.")
    return 0


# ------------------------------------------------------------------ đánh giá (E3) và E2
def _inception(ctx: Context):
    from src.eval.fid import InceptionFeatures, find_inception_weights
    if ctx.a.no_fid:
        return None
    w = find_inception_weights(ctx.a.inception_weights)
    if not w:
        raise SystemExit("Không thấy trọng số Inception (inception_v3_google-0cc3c7bd.pth). Truyền --inception-weights <file>, "
                         "hoặc dùng --no-fid để bỏ FID (chỉ tính FD-MNIST).")
    say(f"  Inception: {w}")
    return InceptionFeatures(w, ctx.device)


def cmd_eval(a) -> int:
    from src.eval.fid import classifier_features
    from src.eval.metrics import evaluate_checkpoint, real_stats_cached
    guard_official_log(a)
    rows = select_rows(read_plan(a.plan), a)
    rows = [r for r in rows if r["experiment"] in EVAL_IMPLEMENTED]
    rows = [r for r in rows if not (r["experiment"] == "E9" and r["variant"].startswith("heldout"))]   # đã có AUROC lúc huấn luyện
    w2 = [r for r in rows if r["experiment"] in WAVE2]
    rows = [r for r in rows if r["experiment"] not in WAVE2]
    if w2:
        code = eval_wave2(a, w2)
        if code or not rows:
            return code
    ctx = Context(a)
    done = done_run_ids(a.log)
    diverged = diverged_run_ids(a.log)
    todo = []
    for r in rows:
        ck = os.path.join(ctx.results, r["run_id"], "model.pt")
        if r["run_id"] in diverged:
            say(f"  bỏ qua {r['run_id']}: lượt huấn luyện đã phân kỳ (diverged), không có mô hình để đo")
        elif not os.path.exists(ck):
            say(f"  bỏ qua {r['run_id']}: chưa có checkpoint ({ck})")
        elif not a.force and f"{r['run_id']}-eval" in done:
            continue
        else:
            todo.append((r, ck))
    say(f"Đánh giá {len(todo)} checkpoint (đã bỏ qua lượt đã có dòng -eval).")
    if a.dry_run or not todo:
        return 0
    inception = _inception(ctx)
    for ds in sorted({r["dataset"] for r, _ in todo}):
        data = ctx.data(ds)
        if ds == "CelebA64":                                      # CelebA không có nhãn lớp nên không có bộ phân loại: chỉ FID
            if inception is None:
                raise SystemExit("CelebA64 chỉ có FID (không có bộ phân loại); không dùng được --no-fid.")
            clf, clf_info, real_clf = None, {"test_acc": None}, None
        else:
            clf, clf_info = ctx.classifier(ds)
            say(f"  bộ phân loại {ds}: độ chính xác test {clf_info['test_acc']:.4f}")
            real_clf = real_stats_cached(ds, data.x_test, lambda x: classifier_features(clf, x), os.path.join(ctx.cache, f"real_clf_{ds}.npz"))
        real_inc = real_stats_cached(ds, data.x_test, inception, os.path.join(ctx.cache, f"real_inception_{ds}.npz")) if inception else None
        real_clf_val = real_inc_val = None
        if any(t[0]["experiment"] == "E9" and t[0]["dataset"] == ds for t in todo):     # E9 chọn cấu hình theo tập kiểm định
            if clf is not None:
                real_clf_val = real_stats_cached(ds, data.x_val, lambda x: classifier_features(clf, x), os.path.join(ctx.cache, f"real_clf_{ds}_val.npz"))
            if inception:
                real_inc_val = real_stats_cached(ds, data.x_val, inception, os.path.join(ctx.cache, f"real_inception_{ds}_val.npz"))
        for r, ck in [t for t in todo if t[0]["dataset"] == ds]:
            if ctx.out_of_time():
                say("Hết ngân sách thời gian; các lượt còn lại chưa đánh giá.")
                return 0
            say(f"=== eval {r['run_id']}")
            try:
                t = time.time()
                e9 = r["experiment"] == "E9"
                ev = evaluate_checkpoint(ck, clf, ctx.device, real_clf, inception, real_inc,
                                         real_clf_val=real_clf_val if e9 else None, real_inc_val=real_inc_val if e9 else None)
                is_e3 = (r["experiment"] == "E1" and r["latent_dim"] == "32") or (r["experiment"] == "E4" and r["variant"] == "baseline")
                log_run(path=a.log, run_id=f"{r['run_id']}-eval", experiment="E3" if is_e3 else r["experiment"], model=r["model"],
                        dataset=ds, latent_dim=int(r["latent_dim"]), seed=int(r["seed"]), fid=ev.get("fid", ""), fid_clf=ev.get("fid_clf", ""),
                        train_time_s=round(time.time() - t, 2), status="ok",
                        notes="" if inception else "không tính FID (thiếu Inception)",
                        config_json={"source_run": r["run_id"], "variant": r["variant"], "n_samples": ev["n"], "hist": ev.get("hist"),
                                     "n_classes": ev.get("n_classes"), "entropy_bits": round(ev["entropy_bits"], 4) if "entropy_bits" in ev else None,
                                     "mean_conf": round(ev["mean_conf"], 4) if "mean_conf" in ev else None,
                                     "cond_acc": ev.get("cond_acc"), "classifier_test_acc": clf_info["test_acc"],
                                     "fid_extractor": "torchvision-inception_v3 (không phải bản TF của FID gốc)" if inception else None,
                                     "fid_val": ev.get("fid_val"), "fid_clf_val": ev.get("fid_clf_val"),
                                     "kaggle_kernel": ctx.kernel})
                msg = f"   FID={ev.get('fid', float('nan')):.2f}"
                if "fid_clf" in ev:
                    msg += f"  FD-clf={ev['fid_clf']:.3f}  lớp hiện diện={ev['n_classes']}/10  entropy={ev['entropy_bits']:.2f} bit"
                if "cond_acc" in ev:
                    msg += f"  độ đúng theo nhãn yêu cầu={ev['cond_acc']:.4f}"
                say(msg)
            except Exception as e:
                traceback.print_exc()
                log_run(path=a.log, run_id=f"{r['run_id']}-eval", experiment=r["experiment"], model=r["model"], dataset=ds,
                        latent_dim=int(r["latent_dim"]), seed=int(r["seed"]), status="error", notes=repr(e)[:300])
                if a.stop_on_error:
                    return 1
    return 0


def eval_wave2(a, rows) -> int:
    """Đo đợt 2 (E10 đến E15) bằng evaluate_extended: FID, FD-MNIST, MNIST IS, Inception IS, PRDC, độ nét, phân bố nhãn.
    Mỗi checkpoint một dòng nhật ký `<run_id><hậu tố>-eval` (hậu tố: -epXX cho E12, -bXXX cho E14, rỗng cho các thí nghiệm khác).
    E12 ở epoch 30 đo thêm FID theo số ảnh n (1k, 2k, 5k, 10k)."""
    from src.eval.fid import classifier_features
    from src.eval.metrics import evaluate_extended, real_stats_cached
    ctx = Context(a)
    done, diverged = done_run_ids(a.log), diverged_run_ids(a.log)
    todo = []
    for r in rows:
        if r["run_id"] in diverged:
            say(f"  bỏ qua {r['run_id']}: lượt huấn luyện đã phân kỳ, không có mô hình để đo")
            continue
        for suf, ck in eval_checkpoints(r, ctx.results):
            if not os.path.exists(ck):
                say(f"  bỏ qua {r['run_id']}{suf}: chưa có checkpoint ({ck})")
            elif a.force or f"{r['run_id']}{suf}-eval" not in done:
                todo.append((r, suf, ck))
    say(f"Đánh giá đợt 2: {len(todo)} checkpoint.")
    if a.dry_run or not todo:
        return 0
    inception = _inception(ctx)
    for ds in sorted({r["dataset"] for r, _, _ in todo}):
        data = ctx.data(ds)
        clf, clf_info = ctx.classifier(ds)
        real_feats = classifier_features(clf, data.x_test)
        real_clf = real_stats_cached(ds, data.x_test, lambda x: classifier_features(clf, x), os.path.join(ctx.cache, f"real_clf_{ds}.npz"))
        real_inc = real_stats_cached(ds, data.x_test, inception, os.path.join(ctx.cache, f"real_inception_{ds}.npz")) if inception else None
        for r, suf, ck in [t for t in todo if t[0]["dataset"] == ds]:
            if ctx.out_of_time():
                say("Hết ngân sách thời gian; các checkpoint còn lại chưa đo.")
                return 0
            rid = f"{r['run_id']}{suf}-eval"
            say(f"=== eval {rid}")
            try:
                t = time.time()
                sizes = (1000, 2000, 5000, 10000) if (r["experiment"] == "E12" and suf == "-ep30") else None
                ev = evaluate_extended(ck, clf, ctx.device, real_clf, real_feats, inception, real_inc, sizes=sizes)
                keep = ("hist", "n_classes", "entropy_bits", "mean_conf", "cond_acc", "is_clf", "is_clf_sd", "is_inc", "is_inc_sd",
                        "precision", "recall", "density", "coverage", "prdc_k", "lap_var", "hf_ratio", "by_n")
                cfgj = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in ev.items() if k in keep}
                if r["experiment"] == "E18":
                    cfgj.update(recon_sharpness(ck, data, ctx, os.path.join(ctx.results, r["run_id"])))
                cfgj.update(source_run=r["run_id"], checkpoint=os.path.basename(ck), variant=r["variant"], n_samples=ev["n"],
                            classifier_test_acc=clf_info["test_acc"], kaggle_kernel=ctx.kernel,
                            fid_extractor="torchvision-inception_v3 (không phải bản TF của FID gốc)" if inception else None)
                log_run(path=a.log, run_id=rid, experiment=r["experiment"], model=r["model"], dataset=ds, latent_dim=int(r["latent_dim"]),
                        seed=int(r["seed"]), fid=ev.get("fid", ""), fid_clf=ev["fid_clf"], train_time_s=round(time.time() - t, 2),
                        status="ok", notes="" if inception else "không tính FID (thiếu Inception)", config_json=cfgj)
                say(f"   FID={ev.get('fid', float('nan')):.2f} FD-clf={ev['fid_clf']:.2f} IS-clf={ev['is_clf']:.2f} "
                    f"P={ev['precision']:.3f} R={ev['recall']:.3f} lớp={ev['n_classes']} entropy={ev['entropy_bits']:.2f}")
            except Exception as e:
                traceback.print_exc()
                log_run(path=a.log, run_id=rid, experiment=r["experiment"], model=r["model"], dataset=ds,
                        latent_dim=int(r["latent_dim"]), seed=int(r["seed"]), status="error", notes=repr(e)[:300])
                if a.stop_on_error:
                    return 1
    return 0


def recon_sharpness(ck: str, data, ctx, out_dir: str) -> dict:
    """E18: độ nét của ẢNH TÁI TẠO (z = mu, 2 000 ảnh test đầu) và của chính 2 000 ảnh test đó (mốc), cùng hàm sharpness như ảnh sinh.
    Lưu thêm lưới tái tạo 16 ảnh test đầu (hàng trên ảnh thật, hàng dưới ảnh tái tạo) vào recon16.png."""
    import torch
    from src.eval.sharpness import sharpness
    from src.sampling import load_checkpoint
    from src.viz import save_grid
    kind, model, _ = load_checkpoint(ck, ctx.device)
    x = data.x_test[:2000]
    with torch.no_grad():
        e = model.encode(x)
        rec = torch.sigmoid(model.decode(e[0] if isinstance(e, tuple) else e))
    s_rec, s_real = sharpness(rec), sharpness(x)
    save_grid(torch.cat([x[:16], rec[:16]]), os.path.join(out_dir, "recon16.png"), f"{os.path.basename(out_dir)}: ảnh thật / tái tạo", ncols=16)
    return {"rec_lap_var": round(s_rec["lap_var"], 6), "rec_hf_ratio": round(s_rec["hf_ratio"], 6),
            "real_lap_var": round(s_real["lap_var"], 6), "real_hf_ratio": round(s_real["hf_ratio"], 6),
            "rec_mse_2000": round(float((rec - x).pow(2).mean()), 6)}


E16_MODELS = {"AE": "E12-AE-z32-ckpt1-s{s}", "VAE": "E12-VAE-z32-ckpt1-s{s}", "BVAE4": "E10-VAE-z32-beta4-s{s}"}


def cmd_e16(a) -> int:
    """E16 (phần của anh Long): nội suy tuyến tính (lerp) so với nội suy cầu (slerp) trên AE, VAE và beta-VAE (beta = 4), z = 32.
    Không huấn luyện: dùng model.pt của E12 (AE, VAE) và E10 (beta = 4), seed 0..4 (chạy `train --ids ...` trước nếu chưa có).
    100 cặp ảnh test cố định (seed 2026; 50 cặp cùng chữ số, 50 cặp khác), 11 bước gồm hai đầu mút. Mỗi (mô hình, kiểu, seed)
    một dòng nhật ký E16-interp-<mô hình>-z32-<lerp|slerp>-s<seed>; đường cong theo bước lưu ở results/E16/e16_stats.json."""
    from src.ae_vae import latent
    from src.sampling import load_checkpoint
    guard_official_log(a)
    ctx = Context(a)
    data = ctx.data("MNIST")
    clf, clf_info = ctx.classifier("MNIST")
    out = os.path.join(ctx.results, "E16")
    os.makedirs(out, exist_ok=True)
    pairs = latent.choose_pairs_balanced(data.y_test, n_same=50, n_diff=50, seed=2026)
    json.dump({"seed": 2026, "steps": 11, "pairs": pairs}, open(os.path.join(out, "cap_noi_suy.json"), "w"), indent=0)
    plan_ids = {r["run_id"] for r in read_plan(a.plan)}
    done = done_run_ids(a.log)
    seeds = [int(s) for s in (a.seeds or "0,1,2,3,4").split(",")]
    allstats = {}
    for s in seeds:
        for name, tmpl in E16_MODELS.items():
            p = os.path.join(ctx.results, tmpl.format(s=s), "model.pt")
            if not os.path.exists(p):
                say(f"  thiếu checkpoint {p}: bỏ qua {name} seed {s}")
                continue
            kind, model, ck = load_checkpoint(p, ctx.device)
            for method in ("lerp", "slerp"):
                rid = f"E16-interp-{name}-z32-{method}-s{s}"
                if rid not in plan_ids:
                    raise SystemExit(f"{rid} không có trong kế hoạch")
                st = latent.interp_experiment(model, ck, clf, data.x_test, data.y_test, pairs, method, steps=11)
                allstats[rid] = st
                if s == seeds[0]:
                    latent.save_path_grid(model, ck, data.x_test, pairs, method, os.path.join(out, f"grid_{name}_{method}_s{s}.png"))
                say(f"  {rid}: mean_conf={st['mean_conf']:.4f} min_conf={st['min_conf']:.4f} ba_lop={st['third_class_rate']:.3f} "
                    f"dai={st['path_len']:.2f} logp_giam={st['logp_drop']:.2f}")
                if a.force or rid not in done:
                    keep = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in st.items() if not k.endswith("_by_step")}
                    log_run(path=a.log, run_id=rid, experiment="E16", model="VAE" if name == "BVAE4" else name, dataset="MNIST",
                            latent_dim=32, seed=s, epochs=30, status="ok", notes=f"nội suy {method}, {len(pairs)} cặp, 11 bước",
                            config_json={**keep, "source_run": tmpl.format(s=s), "method": method, "model_name": name,
                                         "n_pairs": len(pairs), "steps": 11, "pair_seed": 2026,
                                         "classifier_test_acc": clf_info["test_acc"], "kaggle_kernel": ctx.kernel})
    json.dump(allstats, open(os.path.join(out, "e16_stats.json"), "w"), indent=0)
    return 0


def cmd_e2(a) -> int:
    """Hình E2 từ checkpoint E1: bản đồ ẩn 2D (z=2) và nội suy (z=32), AE cạnh VAE."""
    from src.ae_vae import latent
    from src.sampling import load_checkpoint
    guard_official_log(a)
    ctx = Context(a)
    data = ctx.data("MNIST")
    clf, clf_info = ctx.classifier("MNIST")
    out = os.path.join(ctx.results, "E2")
    os.makedirs(out, exist_ok=True)
    pairs = latent.choose_pairs(data.y_test, n_pairs=8, seed=0)
    stats_all = {}
    seeds = [int(s) for s in (a.seeds or "0,1,2").split(",")]
    for s in seeds:
        mods = {}
        for z in (2, 32):
            for kind in ("AE", "VAE"):
                p = os.path.join(ctx.results, f"E1-{kind}-z{z}-s{s}", "model.pt")
                if os.path.exists(p):
                    mods[(kind, z)] = load_checkpoint(p, ctx.device)[1]
                else:
                    say(f"  thiếu checkpoint {p}")
        if all((k, 2) in mods for k in ("AE", "VAE")):
            latent.latent_scatter({k: mods[(k, 2)] for k in ("AE", "VAE")}, data.x_test, data.y_test,
                                  os.path.join(out, f"latent_map_z2_s{s}.png"))
        if all((k, 32) in mods for k in ("AE", "VAE")):
            latent.interpolation_figure({k: mods[(k, 32)] for k in ("AE", "VAE")}, data.x_test, pairs, os.path.join(out, f"interp_z32_s{s}.png"))
            for kind in ("AE", "VAE"):
                st = latent.path_stats(clf, latent.interpolation_paths(mods[(kind, 32)], data.x_test, pairs))
                stats_all[f"{kind}-z32-s{s}"] = st
                say(f"  seed {s} {kind}: mean_conf={st['mean_conf']:.4f} min_conf={st['min_conf']:.4f} step_cv={st['step_cv']:.3f}")
                if a.log and not a.no_log:
                    log_run(path=a.log, run_id=f"E2-interp-{kind}-z32-s{s}", experiment="E2", model=kind, dataset="MNIST", latent_dim=32,
                            seed=s, status="ok", notes="độ tin cậy bộ phân loại dọc đường nội suy",
                            config_json={"mean_conf": st["mean_conf"], "min_conf": st["min_conf"], "step_cv": st["step_cv"],
                                         "n_pairs": len(pairs), "steps": 10, "classifier_test_acc": clf_info["test_acc"],
                                         "kaggle_kernel": ctx.kernel})
    json.dump({"pairs": pairs, "stats": stats_all}, open(os.path.join(out, "e2_stats.json"), "w"), indent=1)
    return 0


def cmd_fidn(a) -> int:
    """E9 (thước đo): FID và FD-MNIST của cùng một checkpoint khi đổi số ảnh sinh n. FID thiên lệch theo n (Chong và Forsyth
    2020), nên mọi bảng chính dùng cùng n = 10 000; lệnh này đo độ lệch đó trên chính mô hình của nhóm. Mỗi (checkpoint, n)
    ghi một dòng `<run_id>-fidn<n>`, thí nghiệm E9. Cần checkpoint trong results/ (chạy `train` trước)."""
    from src.eval.fid import classifier_features
    from src.eval.metrics import evaluate_checkpoint, real_stats_cached
    guard_official_log(a)
    if not a.ids:
        raise SystemExit("fidn cần --ids <run_id,...> của các checkpoint")
    sizes = [int(x) for x in (a.sizes or "1000,2000,5000,10000,20000").split(",")]
    rows = select_rows(read_plan(a.plan), a)
    ctx = Context(a)
    done = done_run_ids(a.log)
    inception = _inception(ctx)
    for ds in sorted({r["dataset"] for r in rows}):
        if ds == "CelebA64":
            raise SystemExit("fidn chỉ dùng cho MNIST và Fashion-MNIST")
        data = ctx.data(ds)
        clf, clf_info = ctx.classifier(ds)
        real_clf = real_stats_cached(ds, data.x_test, lambda x: classifier_features(clf, x), os.path.join(ctx.cache, f"real_clf_{ds}.npz"))
        real_inc = real_stats_cached(ds, data.x_test, inception, os.path.join(ctx.cache, f"real_inception_{ds}.npz")) if inception else None
        diverged = diverged_run_ids(a.log)
        for r in [r for r in rows if r["dataset"] == ds]:
            ck = os.path.join(ctx.results, r["run_id"], "model.pt")
            if r["run_id"] in diverged or not os.path.exists(ck):
                say(f"  bỏ qua {r['run_id']}: lượt đã phân kỳ hoặc chưa có checkpoint ({ck})")
                continue
            for n in sizes:
                rid = f"{r['run_id']}-fidn{n}"
                if rid in done and not a.force:
                    continue
                t = time.time()
                ev = evaluate_checkpoint(ck, clf, ctx.device, real_clf, inception, real_inc, n=n)
                log_run(path=a.log, run_id=rid, experiment="E9", model=r["model"], dataset=ds, latent_dim=int(r["latent_dim"]),
                        seed=int(r["seed"]), fid=ev.get("fid", ""), fid_clf=ev.get("fid_clf", ""), train_time_s=round(time.time() - t, 2),
                        status="ok", config_json={"source_run": r["run_id"], "variant": f"n_{n}", "n_samples": n,
                                                  "classifier_test_acc": clf_info["test_acc"], "kaggle_kernel": ctx.kernel})
                say(f"  {rid}: FID={ev.get('fid', float('nan')):.2f}  FD-clf={ev['fid_clf']:.3f}")
    return 0


def cmd_list(a) -> int:
    plan = read_plan(a.plan)
    rows = select_rows(plan, a)
    done = done_run_ids(a.log)
    for r in rows:
        mark = "xong" if r["run_id"] in done else ("chưa cài" if r["experiment"] not in TRAIN_IMPLEMENTED else "chờ")
        say(f"{mark:9s} {r['run_id']:38s} {r['dataset']:13s} z={r['latent_dim']:<4s} epochs={r['epochs']}")
    say(f"{len(rows)} lượt khớp bộ lọc; {sum(r['run_id'] in done for r in rows)} đã xong trong {a.log}")
    return 0


# ------------------------------------------------------------------ dòng lệnh
def build_parser():
    p = argparse.ArgumentParser(prog="python -m src.runner", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, help_ in (("train", cmd_train, "huấn luyện các lượt trong kế hoạch"), ("eval", cmd_eval, "đánh giá checkpoint (FID, FD-MNIST, histogram)"),
                            ("e2", cmd_e2, "hình E2 từ checkpoint E1"), ("list", cmd_list, "liệt kê kế hoạch và lượt đã xong"),
                            ("fidn", cmd_fidn, "E9: FID của một checkpoint theo số ảnh sinh n"),
                            ("e16", cmd_e16, "E16: nội suy lerp và slerp trên checkpoint E12, E10")):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        s.add_argument("--plan", default=DEFAULT_PLAN)
        s.add_argument("--log", default=LOG_PATH, help="nhật ký (mặc định: nhat_ky_thi_nghiem.csv chính thức)")
        s.add_argument("--results", default=DEFAULT_RESULTS)
        s.add_argument("--ids", help="danh sách run_id, ngăn cách bằng dấu phẩy")
        s.add_argument("--experiment")
        s.add_argument("--model")
        s.add_argument("--variant")
        s.add_argument("--z", type=int)
        s.add_argument("--seeds", help="ví dụ 0,1,2")
        s.add_argument("--data-dir", dest="data_dir")
        s.add_argument("--epochs", type=int, help="CHỈ để chạy thử; ghi đè số epoch của kế hoạch, kèm --log khác")
        s.add_argument("--batch-size", dest="batch_size", type=int, default=128)
        s.add_argument("--lr", type=float, help="ghi đè lr (mặc định 1e-3 cho AE/VAE, 2e-4 cho GAN)")
        s.add_argument("--fake-data", dest="fake_data", action="store_true", help="dữ liệu giả cỡ nhỏ để kiểm thử mã")
        s.add_argument("--cpu", action="store_true")
        s.add_argument("--force", action="store_true", help="chạy lại cả lượt đã có kết quả")
        s.add_argument("--dry-run", dest="dry_run", action="store_true")
        s.add_argument("--stop-on-error", dest="stop_on_error", action="store_true")
        s.add_argument("--time-guard", dest="time_guard", type=int, default=0, help="không bắt đầu lượt mới sau từng ấy giây")
        s.add_argument("--kernel", help="tên kernel Kaggle (ghi vào config_json làm bằng chứng ai chạy)")
        s.add_argument("--inception-weights", dest="inception_weights")
        s.add_argument("--no-fid", dest="no_fid", action="store_true", help="bỏ FID (chỉ tính FD-MNIST), dùng khi chưa có trọng số Inception")
        s.add_argument("--nguoi", help="(E9) chỉ chạy phần của một người: Long, Tân, Nghĩa hoặc Tươi")
        s.add_argument("--sizes", help="(fidn) các số ảnh sinh, ví dụ 1000,2000,5000,10000,20000")
        s.add_argument("--no-log", dest="no_log", action="store_true", help="(e2) không ghi dòng nhật ký, chỉ vẽ hình")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    os.makedirs(a.results, exist_ok=True)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
