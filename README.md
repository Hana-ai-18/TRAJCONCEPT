# TrajConcept

## Chạy

```bash
bash run.sh
```

Tự cài môi trường, tải dữ liệu, chạy test, rồi nộp chuỗi job SLURM: dev → chọn biến thể → final → bảng và hình.

Cần: Linux, SLURM, Python ≥ 3.10, internet ở node đăng nhập, khoảng 5 GB trống. Không cần GPU.

## Tuỳ chọn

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
| `LOCAL=1` | chạy không cần SLURM |

## Theo dõi

```bash
bash run.sh status
```

Job lỗi hoặc hết giờ: chạy lại `bash run.sh`, phần đã xong được bỏ qua.

## Kết quả

- `results/paper/tables/`: bảng LaTeX, `summary.csv`
- `results/paper/figures/`: hình PDF, PNG
- `results/selection.json`: biến thể được chọn

```bash
tar czf paper_pack.tgz results/paper results/selection.json results/final/prereg.json
```
