# TrajConcept

## Chạy

```bash
bash run.sh
```

Tự cài môi trường, tải dữ liệu, chạy test, rồi nộp chuỗi job SLURM: dev → chọn biến thể → final → bảng và hình.

Cần: Linux, SLURM, Python ≥ 3.10, internet ở node đăng nhập, khoảng 5 GB trống. 

<!-- ## Tuỳ chọn

```bash
SLURM_PARTITION=normal SLURM_QOS=cpu bash run.sh
```

| Biến | Mặc định |
|---|---|
| `SLURM_PARTITION`, `SLURM_QOS`, `SLURM_ACCOUNT`, `SLURM_EXTRA` | trống |
| `N_JOBS`, `CPUS`, `MEM` | 3, 8, 32G |
| `TIME_DEV`, `TIME_FINAL` | 0-12:00:00, 3-00:00:00 |
| `PYTHON` | tự tạo `.venv` |
| `PRESET=smoke` | chạy thử nhỏ (~30 phút) |
| `LOCAL=1` | chạy không cần SLURM | -->

## Theo dõi

```bash
bash run.sh status
```

## Kết quả

Tự lưu trong `results/`:

- `results/paper/tables/`: bảng LaTeX, `summary.csv`
- `results/paper/figures/`: hình PDF, PNG
- `results/selection.json`: biến thể được chọn
- `results/dev/`, `results/final/`: kết quả từng cấu hình

## Tải về máy

Trên server, đóng gói:

```bash
cd <thư mục code>
tar czf paper_pack.tgz results/paper results/selection.json results/final/prereg.json
tar czf results_full.tgz --exclude="*/cache" results
```

Trên máy cá nhân:

```bash
scp <user>@<server>:<thư mục code>/paper_pack.tgz .
scp <user>@<server>:<thư mục code>/results_full.tgz .
tar xzf paper_pack.tgz
```
