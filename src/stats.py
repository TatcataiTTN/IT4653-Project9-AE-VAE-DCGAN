"""Thống kê cho kết luận có độ tin cậy (E10 đến E15): khoảng tin cậy bootstrap theo seed, kiểm định Welch và hoán vị.

Đơn vị lấy mẫu là SEED (mỗi seed là một lần huấn luyện độc lập), không phải từng ảnh: độ bất định cần báo cáo là độ dao động giữa
các lần huấn luyện. Với n = 3 đến 5 seed, khoảng tin cậy bootstrap khá rộng; đó chính là thông tin cần đưa vào báo cáo.
"""
import itertools
import math
import random


def mean_ci(xs, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0):
    """(trung bình, cận dưới, cận trên) của khoảng tin cậy bootstrap phân vị cho trung bình."""
    xs = [float(x) for x in xs]
    if len(xs) < 2:
        return (xs[0] if xs else float("nan"), float("nan"), float("nan"))
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n_boot))
    lo, hi = boots[int(alpha / 2 * n_boot)], boots[int((1 - alpha / 2) * n_boot) - 1]
    return (sum(xs) / len(xs), lo, hi)


def welch(a, b):
    """Kiểm định t Welch (phương sai không bằng nhau): (t, bậc tự do, p hai phía). p dùng phân phối t qua hàm beta không hoàn chỉnh."""
    a, b = [float(x) for x in a], [float(x) for x in b]
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    se2 = va / len(a) + vb / len(b)
    if se2 == 0:
        return (float("inf") if ma != mb else 0.0, float("nan"), 0.0 if ma != mb else 1.0)
    t = (ma - mb) / math.sqrt(se2)
    df = se2 ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
    return (t, df, _t_sf2(abs(t), df))


def permutation_p(a, b, n_perm: int = 20000, seed: int = 0, exact_max: int = 50000):
    """p hai phía của kiểm định hoán vị cho chênh lệch trung bình (không giả định phân phối chuẩn).

    Khi số cách chia nhóm C(n_a + n_b, n_a) không quá exact_max thì liệt kê đủ mọi cách chia (p chính xác,
    ví dụ 5 so với 5 seed có 252 cách, p nhỏ nhất là 2/252); nếu nhiều hơn thì lấy mẫu n_perm hoán vị ngẫu nhiên.
    """
    a, b = [float(x) for x in a], [float(x) for x in b]
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    pool = a + b
    if math.comb(len(pool), len(a)) <= exact_max:
        tot, hit = sum(pool), 0
        n = 0
        for idx in itertools.combinations(range(len(pool)), len(a)):
            sa = sum(pool[i] for i in idx)
            n += 1
            if abs(sa / len(a) - (tot - sa) / len(b)) >= obs - 1e-12:
                hit += 1
        return hit / n
    rng, hit = random.Random(seed), 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        pa, pb = pool[:len(a)], pool[len(a):]
        if abs(sum(pa) / len(pa) - sum(pb) / len(pb)) >= obs - 1e-12:
            hit += 1
    return (hit + 1) / (n_perm + 1)


def _betacf(a, b, x, it=200, eps=3e-14):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1) < eps:
            break
    return h


def _betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    return bt * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * _betacf(b, a, 1 - x) / b


def _t_sf2(t, df):
    """P(|T| >= t) với T ~ t(df)."""
    return _betai(df / 2, 0.5, df / (df + t * t))
