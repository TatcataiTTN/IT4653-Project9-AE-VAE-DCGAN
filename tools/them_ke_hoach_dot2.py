"""Thêm các lượt của đợt 2 (E10 đến E15, phần của Nghĩa) vào ke_hoach_lan_chay.csv. Chạy lại không thêm trùng.

    python3 tools/them_ke_hoach_dot2.py

Thiết kế (chốt TRƯỚC khi chạy, xem De_xuat_thi_nghiem_bo_sung.md ở thư mục môn):
  E10  rate–distortion của VAE: beta 0,1..4, KL annealing 10 epoch, free bits 0,5 nat/chiều; z = 32 (5 seed), z = 128 (3 seed)
  E11  ba sự cố của GAN: baseline, loss bão hòa, loss bão hòa + lr D 1e-3, D 5 bước/G, "bỏ mẹo DCGAN" (không BN, lr 1e-3,
       beta1 0,9), z = 2, và "bỏ mẹo DCGAN" + phạt R1 gamma 10; 3 seed, có theo dõi mỗi epoch
  E12  so sánh chính AE, VAE, DCGAN với n = 5 seed, lưu checkpoint ở epoch 1, 5, 10, 20, 30
  E13  tiến trình sụp đổ: 4 cấu hình GAN, 60 epoch, theo dõi mỗi 100 bước, khung ảnh mỗi 500 bước; 3 seed
  E14  cùng ngân sách 200 giây GPU (chỉ tính bước cập nhật), mốc 25/50/100/200 giây; AE, VAE, DCGAN; 5 seed
  E15  bản đồ lr G x lr D cho DCGAN, lưới 4 x 4, 3 seed
"""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = os.path.join(ROOT, "ke_hoach_lan_chay.csv")
COLS = ["run_id", "experiment", "model", "dataset", "latent_dim", "variant", "seed", "epochs", "loai", "trang_thai", "ghi_chu"]


def rid(exp, model, z, variant, seed):
    v = "" if variant in ("", "baseline") else "-" + variant.replace("_", "").replace("+", "-")
    return f"{exp}-{model}-z{z}{v}-s{seed}"


def rows():
    out = []
    def add(exp, model, z, variant, seeds, epochs, note):
        for s in seeds:
            out.append(dict(run_id=rid(exp, model, z, variant, s), experiment=exp, model=model, dataset="MNIST", latent_dim=z,
                            variant=variant, seed=s, epochs=epochs, loai="dot2", trang_thai="ke_hoach", ghi_chu=f"Nghĩa; {note}"))
    for b in ("0.1", "0.25", "0.5", "1", "2", "4"):
        add("E10", "VAE", 32, f"beta_{b}", range(5), 30, "rate-distortion")
    add("E10", "VAE", 32, "anneal_10", range(5), 30, "KL annealing")
    add("E10", "VAE", 32, "fb_0.5", range(5), 30, "free bits")
    for v in ("beta_0.25", "beta_1", "beta_4", "fb_0.5"):
        add("E10", "VAE", 128, v, range(3), 30, "rate-distortion z=128")
    for v, z in (("baseline", 32), ("gloss_sat", 32), ("gloss_sat+lrd_1e-3", 32), ("dsteps_5", 32),
                 ("bn_0+lr_1e-3+b1_0.9", 32), ("z_2", 2), ("bn_0+lr_1e-3+b1_0.9+r1_10", 32)):
        add("E11", "DCGAN", z, v, range(3), 30, "sự cố GAN")
    for m in ("AE", "VAE", "DCGAN"):
        add("E12", m, 32, "ckpt_1", range(5), 30, "n=5, checkpoint theo epoch")
    for v, z in (("mon_100", 32), ("mon_100+z_2", 2), ("mon_100+bn_0+lr_1e-3+b1_0.9", 32), ("mon_100+gloss_sat+lrd_1e-3", 32)):
        add("E13", "DCGAN", z, v, range(3), 60, "tiến trình sụp đổ")
    for m in ("AE", "VAE", "DCGAN"):
        add("E14", m, 32, "budget_200", range(5), 400, "cùng 200 giây GPU (epochs là trần)")
    for g in ("5e-5", "2e-4", "5e-4", "1e-3"):
        for d in ("5e-5", "2e-4", "5e-4", "1e-3"):
            add("E15", "DCGAN", 32, f"lrg_{g}+lrd_{d}", range(3), 30, "bản đồ lr")
    return out


if __name__ == "__main__":
    with open(PLAN, newline="", encoding="utf-8") as f:
        have = {r["run_id"] for r in csv.DictReader(f)}
    new = [r for r in rows() if r["run_id"] not in have]
    assert len({r["run_id"] for r in rows()}) == len(rows()), "run_id bị trùng trong thiết kế"
    with open(PLAN, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        for r in new:
            w.writerow(r)
    print(f"thêm {len(new)} dòng (tổng thiết kế {len(rows())})")
