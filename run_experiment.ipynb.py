{
  "cells": [
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "7lRLlOi3_Ri9",
        "outputId": "52833891-0c39-4caf-aeac-65d684a02be4"
      },
      "outputs": [],
      "source": [
        "!nvidia-smi\n",
        "\n",
        "import torch\n",
        "print(\"PyTorch CUDA available:\", torch.cuda.is_available())\n",
        "if torch.cuda.is_available():\n",
        "    print(\"GPU Device:\", torch.cuda.get_device_name(0))"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "VTOfkFjgBbNT",
        "outputId": "6c9d3673-9ba4-416d-ec0f-f343fda1409b"
      },
      "outputs": [],
      "source": [
        "# Thay URL repo của bạn vào đây\n",
        "REPO_URL = \"https://github.com/Son-Le-007/DIP-ResShift-evaluation-experiment.git\"\n",
        "REPO_NAME = \"DIP-ResShift-evaluation-experiment\"\n",
        "\n",
        "# Clone kèm tất cả submodules (bao gồm external/ResShift)\n",
        "!git clone --recurse-submodules {REPO_URL}\n",
        "\n",
        "# Di chuyển vào thư mục gốc của repo\n",
        "%cd {REPO_NAME}\n",
        "\n",
        "# Đảm bảo submodule đã được init & update đầy đủ\n",
        "!git submodule update --init --recursive\n",
        "!ls -la external/ResShift"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "OG18Z4jcBbW9",
        "outputId": "09fe1997-95d2-4f60-d95f-b22673a22bc0"
      },
      "outputs": [],
      "source": [
        "# Cài đặt công cụ quản lý package uv\n",
        "!pip install -q uv\n",
        "\n",
        "# Đồng bộ các dependencies theo README\n",
        "!uv sync"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "WFuWg0Z0BbZG",
        "outputId": "231de935-f2d6-4345-f446-15bd783e0d49"
      },
      "outputs": [],
      "source": [
        "from google.colab import drive\n",
        "drive.mount('/content/drive')\n",
        "\n",
        "ZIP_PATH = \"//content/drive/MyDrive/DIP/K2024-CLC-XLAV-STD/1.5.Data/data.zip\"\n",
        "\n",
        "# Tạo sẵn thư mục experiment (nếu chưa có)\n",
        "!mkdir -p experiment\n",
        "\n",
        "# Giải nén vào experiment/ -> tự động tạo thành experiment/data/<tên_dataset>/\n",
        "# (Cờ -o dùng để tự động ghi đè nếu thư mục đã tồn tại)\n",
        "!unzip -q -o \"{ZIP_PATH}\" -d experiment/\n",
        "\n",
        "# Kiểm tra lại xem 3 thư mục dataset đã nằm đúng trong experiment/data/ chưa\n",
        "!ls -la experiment/data/\n"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "N1eom8uSBbbY",
        "outputId": "8eaba5f4-214e-4ccb-b194-40cc4c066ed2"
      },
      "outputs": [],
      "source": [
        "# Chạy thử nghiệm bicubic_x4\n",
        "!MPLBACKEND=Agg uv run python experiment/cli/run_experiment.py --experiment bicubic_x4 --datasets BSD100\n",
        "\n",
        "# Chạy thử nghiệm realesrgan_x4\n",
        "!MPLBACKEND=Agg uv run python experiment/cli/run_experiment.py --experiment realesrgan_x4 --datasets BSD100"
      ]
    }
  ],
  "metadata": {
    "accelerator": "GPU",
    "colab": {
      "gpuType": "T4",
      "provenance": []
    },
    "kernelspec": {
      "display_name": "Python 3",
      "name": "python3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 0
}
