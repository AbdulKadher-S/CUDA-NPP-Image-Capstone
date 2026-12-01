# GPU Image Processing with Custom CUDA Kernels

GPU Specialization Capstone Project (CUDA at Scale for the Enterprise)

## Description
This project processes a batch of 20 grayscale images (512x512) on the GPU. Each image goes through two custom CUDA kernels:
1. **5x5 Gaussian blur** to reduce noise.
2. **Sobel edge detection** to find edges in the blurred image.

Each kernel runs with a 16x16 thread block per tile of pixels, and the work is timed with CUDA events.

## Environment
- Google Colab, Tesla T4 GPU
- CUDA 13.0 (nvcc 13.0.88)
- Python (OpenCV, NumPy) used only to generate test images and convert outputs to PNG

## How to run
```bash
git clone https://github.com/AbdulKadher-S/CUDA-NPP-Image-Capstone.git
cd CUDA-NPP-Image-Capstone
# generate test images into data/input/ (see the notebook), then:
nvcc -o capstone src/main.cu
./capstone data/input data/output
```

## Results
- 20 images processed in 1.249 ms total GPU kernel time (about 0.05 ms per image after warm-up; the first image is slower because of GPU warm-up).
- Original, blurred and edge output for one image:

![comparison](data/output/png/comparison.png)

## Proof of execution
- `logs/execution_log.txt`: program output with GPU name and timings
- `logs/gpu_info.txt`: nvidia-smi and nvcc versions
- `logs/build_log.txt`: compile log
- `data/output/`: output images (PGM and PNG)
- `proof_of_execution.zip`: all of the above

## Notes
NPP's `nppiFilterGaussBorder` was not available in this environment, so both filters are implemented as custom CUDA kernels.
