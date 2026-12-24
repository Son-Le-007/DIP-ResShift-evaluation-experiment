# Pipeline thực nghiệm Super-Resolution

Pipeline được xây dựng để thực nghiệm bài toán Single Image Super-Resolution (SISR), sử dụng ResShift làm mô hình tái tạo ảnh và Bicubic Interpolation làm phương pháp baseline. Các thực nghiệm khảo sát ảnh hưởng của hai phương pháp tạo dữ liệu đầu vào Low-Resolution (LR): Bicubic Degradation và Real-ESRGAN Degradation.

## Clone repository

Clone repository cùng các Git submodule:

git clone --recurse-submodules <repository-url>
cd <repository-folder>

Nếu đã clone repository mà chưa tải submodule:

git submodule update --init --recursive

## 1. Cấu trúc thư mục

```text
.
├── experiment/
│   ├── cli/
│   │   └── run_experiment.py
│   ├── configs/
│   │   └── experiment_config.json
│   ├── data/
│   │   ├── BSD100/
│   │   │   ├── HR/
│   │   │   └── LR/
│   │   └── URBAN100/
│   │       ├── HR/
│   │       └── LR/
│   ├── results/
│   │   ├── bicubic_x4/
│   │   └── realesrgan_x4/
│   ├── src/
│   └── README.md
├── external/
│   └── ResShift/             # ResShift Git submodule
├── run_experiment.ipynb      # Google Colab notebook
├── pyproject.toml
└── uv.lock
```

| Thành phần | Chức năng |
|---|---|
| `experiment/cli/` | Chứa CLI entrypoint để khởi chạy và điều phối thực nghiệm. |
| `experiment/configs/` | Lưu cấu hình thực nghiệm và evaluation metrics. |
| `experiment/data/` | Lưu dữ liệu HR gốc và LR được tạo trong quá trình preprocessing. |
| `experiment/results/` | Lưu ảnh SR, kết quả đánh giá và các hình ảnh trực quan hóa. |
| `experiment/src/` | Chứa các module triển khai preprocessing, inference, evaluation và visualization. |
| `external/ResShift/` | Mã nguồn chính thức của ResShift, được quản lý dưới dạng Git submodule. |
| `run_experiment.ipynb` | Notebook hỗ trợ thực thi pipeline trên Google Colab. |

## 2. Chuẩn bị dữ liệu

### 2.1. Nguồn dữ liệu

Tải file `data.zip` chứa các dataset từ [Google Drive – Dataset](https://drive.google.com/file/d/1lNZCfYaXNfB4Znenrmk8xXxtidBoGvOz/view?usp=drive_link).


Sau khi giải nén, đặt nguyên thư mục `data/` trực tiếp vào `experiment/`, đảm bảo cấu trúc như sau:

```text
experiment/
└── data/
    ├── BSD100/
    │   ├── HR/
    │   └── LR/
    └── URBAN100/
        ├── HR/
        └── LR/
```

Trong đó:

- **HR (High-Resolution):** chứa ảnh độ phân giải cao gốc, được sử dụng làm ground truth trong quá trình đánh giá.
- **LR (Low-Resolution):** chứa ảnh độ phân giải thấp, được tạo tự động từ ảnh HR theo phương pháp degradation tương ứng với từng experiment.

Người dùng chỉ cần chuẩn bị ảnh gốc trong `HR/`. Pipeline sẽ tạo hoặc cập nhật dữ liệu trong `LR/` ở giai đoạn preprocessing. Mỗi dataset cần có ít nhất một ảnh `.png` trong thư mục `HR/`.

## 3. Cấu hình thực nghiệm

### 3.1. Tệp cấu hình

Tệp `experiment/configs/experiment_config.json` là nơi khai báo các thiết lập của pipeline. Mỗi experiment được định nghĩa độc lập trong trường `experiments`, cho phép thay đổi phương pháp degradation, mô hình và các tham số liên quan mà không cần sửa mã nguồn xử lý.

Các thành phần cấu hình chính:

| Trường | Ý nghĩa |
|---|---|
| `default_experiment` | Experiment được chọn khi không chỉ định `--experiment` trên CLI. |
| `datasets_root` | Đường dẫn thư mục chứa các dataset. |
| `results_root` | Đường dẫn lưu kết quả thực nghiệm. |
| `resshift_repo` | Đường dẫn đến mã nguồn ResShift. |
| `experiments` | Danh sách các experiment được khai báo. |
| `metrics` | Danh sách evaluation metrics được sử dụng. |

Mỗi experiment có các thành phần:

| Trường | Ý nghĩa |
|---|---|
| `scale` | Hệ số phóng đại, ví dụ `4` tương ứng với Super-Resolution ×4. |
| `degradation` | Phương pháp chuyển đổi ảnh HR thành ảnh LR. |
| `baseline` | Phương pháp tái tạo ảnh dùng làm baseline để so sánh. |
| `seed` | Random seed nhằm kiểm soát các thao tác ngẫu nhiên có hỗ trợ seed. |
| `degradation_params` | Các tham số điều khiển quá trình degradation, tùy thuộc phương pháp được chọn. |
| `model` | Cấu hình mô hình ResShift, bao gồm tên mô hình, task và version. |

Đối với Real-ESRGAN Degradation, `degradation_params` có thể bao gồm các tham số liên quan đến blur, downsampling, noise và JPEG compression. Các giá trị cụ thể được xác định trong tệp JSON.

### 3.2. Các experiment hiện tại

| Experiment ID | Degradation | Mô hình tái tạo | Scale |
|---|---|---|---|
| `bicubic_x4` | Bicubic Degradation | ResShift | ×4 |
| `realesrgan_x4` | Real-ESRGAN Degradation | ResShift | ×4 |

Trong đó, **experiment ID** là định danh nội bộ của một cấu hình thực nghiệm. Nó được sử dụng để phân biệt các nhóm kết quả và không phải tên của một mô hình độc lập.

Hai phương pháp degradation tạo ra hai loại dữ liệu LR khác nhau, trong khi ResShift được sử dụng để thực hiện quá trình tái tạo ảnh SR. Bicubic Interpolation được áp dụng riêng để tạo kết quả baseline trên cùng dữ liệu LR.

### 3.3. Cấu hình inference

Ba tham số inference của ResShift có thể được ghi đè trực tiếp thông qua CLI:

| Tham số | CLI flag | Giá trị được chấp nhận | Khi không truyền flag |
|---|---|---|---|
| Chop size | `--chop-size` | `64`, `256`, `512` | ResShift sử dụng mặc định. |
| Chop stride | `--chop-stride` | Số nguyên dương | ResShift sử dụng mặc định hoặc cơ chế tự tính theo implementation. |
| Batch size | `--batch-size` | Số nguyên dương | ResShift sử dụng mặc định. |

Các tham số này lần lượt điều khiển kích thước vùng ảnh khi chia ảnh để inference, bước dịch chuyển giữa các vùng và số lượng mẫu xử lý trong một batch.

Nếu không truyền một flag, pipeline không gửi tham số tương ứng đến ResShift. Vì vậy, giá trị mặc định hoàn toàn do implementation của ResShift quyết định.

## 4. Thực thi thực nghiệm

### 4.1. Thiết lập môi trường

Cài đặt dependencies bằng `uv`:

```bash
uv sync
```

Đảm bảo Git submodule ResShift đã được khởi tạo tại `external/ResShift`.

### 4.2. Lệnh tái tạo thực nghiệm trong báo cáo

Để tái tạo các kết quả được sử dụng trong báo cáo, thực thi lệnh dưới đây từ thư mục gốc của repository. Pipeline sẽ tự động chạy đồng thời cả hai experiment (`bicubic_x4`, `realesrgan_x4`) trên hai dataset (`BSD100`, `URBAN100`), với đầy đủ bốn stage của pipeline.

```bash
uv run python experiment/cli/run_experiment.py \
    --experiment bicubic_x4 realesrgan_x4 \
    --datasets BSD100 URBAN100 \
    --stages preprocess inference evaluate visualize \
    --chop-size 512 \
    --chop-stride 448 \
    --batch-size 1
```

Các tham số inference được cố định nhằm thống nhất cấu hình khi thực thi ResShift. Sau khi hoàn tất, kết quả được lưu trong `experiment/results/` theo experiment và dataset tương ứng.

### 4.3. Thực thi bằng CLI

Các lệnh được chạy từ thư mục gốc của repository.

Chạy một experiment trên dataset cụ thể:

```bash
uv run python experiment/cli/run_experiment.py --experiment bicubic_x4 --datasets BSD100

uv run python experiment/cli/run_experiment.py --experiment realesrgan_x4 --datasets BSD100
```

Chạy trên toàn bộ dataset hợp lệ:

```bash
uv run python experiment/cli/run_experiment.py --experiment bicubic_x4
```

Khi không truyền `--datasets`, pipeline tự động phát hiện tất cả dataset có ít nhất một ảnh `.png` trong `experiment/data/<dataset>/HR/` và lần lượt xử lý chúng.

### 4.4. Ghi đè tham số inference

Ví dụ ghi đè cả ba tham số:

```bash
uv run python experiment/cli/run_experiment.py \
    --experiment bicubic_x4 \
    --datasets BSD100 \
    --chop-size 64 \
    --chop-stride 48 \
    --batch-size 1
```

Ba flag có thể được sử dụng độc lập. Nếu không truyền flag, pipeline giữ nguyên mặc định của ResShift.

### 4.5. Thực thi theo từng giai đoạn

Pipeline hỗ trợ bốn giai đoạn, được điều khiển thông qua `--stages`:

| Stage | Chức năng |
|---|---|
| `preprocess` | Tạo ảnh LR từ ảnh HR theo degradation đã khai báo; đồng thời tạo ảnh baseline Bicubic và lưu thông tin thời gian tương ứng. |
| `inference` | Chạy mô hình ResShift trên ảnh LR để tạo ảnh SR. |
| `evaluate` | So sánh ảnh SR với ground truth HR bằng các evaluation metrics đã cấu hình; lưu kết quả theo từng ảnh và thống kê tổng hợp. |
| `visualize` | Tạo biểu đồ metrics, bảng tổng hợp và hình ảnh so sánh trực quan giữa các phương pháp. |

Ví dụ chỉ thực hiện preprocessing và inference:

```bash
uv run python experiment/cli/run_experiment.py \
    --experiment bicubic_x4 \
    --datasets BSD100 \
    --stages preprocess inference
```

Thực hiện evaluation và visualization từ kết quả đã có:

```bash
uv run python experiment/cli/run_experiment.py \
    --experiment bicubic_x4 \
    --datasets BSD100 \
    --stages evaluate visualize
```

Có thể kết hợp các stage theo nhu cầu. Nếu chỉ muốn tạo lại hình ảnh trực quan hóa từ kết quả hiện có:

```bash
uv run python experiment/cli/run_experiment.py \
    --experiment bicubic_x4 \
    --datasets BSD100 \
    --stages visualize
```

### 4.6. Thực thi trên Google Colab

Tệp `run_experiment.ipynb` cung cấp quy trình thực nghiệm trên Google Colab, bao gồm thiết lập môi trường, chuẩn bị dữ liệu, thực thi pipeline và kiểm tra kết quả.

Mở notebook bằng Google Colab và thực thi lần lượt các cell theo hướng dẫn trong notebook. Notebook hỗ trợ thực thi trong môi trường GPU được Colab cung cấp.

## 5. Tổ chức và đánh giá kết quả

### 5.1. Cấu trúc lưu trữ

Kết quả được phân chia theo experiment và dataset:

```text
results/
└── <experiment>/
    └── <dataset>/
        ├── SR/
        │   ├── Bicubic_x4/
        │   └── ResShift_x4/
        ├── metrics/
        │   ├── bicubic_timing_x4.json
        │   ├── resshift_timing_x4.json
        │   ├── per_image_metrics_x4.csv
        │   └── summary_x4.json
        └── visualizations/
            ├── metric-plots/
            │   ├── summary_table.csv
            │   └── summary_table.md
            └── side-by-side-comparison/
```

- `<experiment>`: định danh cấu hình thực nghiệm, xác định phương pháp degradation và cấu hình mô hình được sử dụng.
- `<dataset>`: dataset tương ứng với kết quả, ví dụ `BSD100` hoặc `URBAN100`.

Ví dụ, `results/bicubic_x4/BSD100/` chứa toàn bộ kết quả khi thực hiện experiment `bicubic_x4` trên dataset `BSD100`.

### 5.2. Các loại kết quả

| Đường dẫn | Nội dung |
|---|---|
| `SR/Bicubic_x4/` | Ảnh SR được tái tạo bằng Bicubic Interpolation, đóng vai trò baseline. |
| `SR/ResShift_x4/` | Ảnh SR được tái tạo bằng mô hình ResShift. |
| `metrics/per_image_metrics_x4.csv` | Kết quả evaluation metrics trên từng ảnh. |
| `metrics/summary_x4.json` | Thống kê tổng hợp các metrics, bao gồm Mean và Standard Deviation. |
| `metrics/bicubic_timing_x4.json` | Thời gian thực thi của phương pháp Bicubic. |
| `metrics/resshift_timing_x4.json` | Thời gian inference của ResShift. |
| `visualizations/metric-plots/` | Các biểu đồ metrics và bảng tổng hợp kết quả ở định dạng CSV, Markdown. |
| `visualizations/side-by-side-comparison/` | Hình ảnh so sánh trực quan giữa HR, LR, Bicubic và ResShift. |

Tệp `summary_table.md` cung cấp bảng tổng hợp thuận tiện cho việc trình bày và đối chiếu kết quả định lượng. Thư mục `side-by-side-comparison/` hỗ trợ đánh giá định tính chất lượng ảnh tái tạo.

### 5.3. Evaluation metrics

Danh sách metrics được khai báo trong trường `metrics` của `experiment_config.json`. Mỗi metric liên kết với một hàm đánh giá thông qua module path tương ứng.

Các kết quả được lưu theo từng ảnh trong `per_image_metrics_x4.csv` và tổng hợp trong `summary_x4.json`, phục vụ việc so sánh hiệu năng giữa ResShift và Bicubic baseline.

## 6. Mã nguồn và quản lý dependencies

- `experiment/src/`: triển khai các chức năng cấu hình, preprocessing, inference, evaluation và visualization.
- `experiment/cli/`: cung cấp giao diện dòng lệnh để điều phối thực nghiệm.
- `external/ResShift/`: mã nguồn ResShift chính thức, được quản lý dưới dạng Git submodule.
- `pyproject.toml` và `uv.lock`: khai báo dependencies và khóa phiên bản môi trường thực nghiệm.

## 7. Third-party Components

This project uses [ResShift](https://github.com/zsyOAOA/ResShift) as an external dependency, included as a Git submodule at `external/ResShift`.

- **Original repository:** https://github.com/zsyOAOA/ResShift
- **License:** [S-Lab License 1.0](https://github.com/zsyOAOA/ResShift/blob/journal/LICENSE)
- **Usage:** ResShift is used for pretrained image super-resolution inference. Its original source code is maintained in the submodule without modification.

Please refer to the original repository and its license for the applicable terms of use and redistribution.