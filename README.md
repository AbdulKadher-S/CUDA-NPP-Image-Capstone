# GPU Image Processing with Custom CUDA Kernels

GPU Specialization Capstone Project (CUDA at Scale for the Enterprise)

## Description
This project processes a large batch of grayscale images on the GPU. Each image goes through two custom CUDA kernels, one thread per output pixel:
1. **5x5 Gaussian blur** (binomial weights 1-4-6-4-1, normalized by 256) to reduce noise.
2. **Sobel edge detection** on the blurred image, producing the gradient magnitude.

Both kernels use 16x16 thread blocks, replicate-style border handling, and are timed with CUDA events. The program reads every `.pgm` file in an input folder and writes `blur_*` and `edge_*` results to an output folder.

## Environment
- Google Colab, Tesla T4 GPU (15 GB)
- CUDA 13.0 (nvcc 13.0.88), driver 580.82.07
- Python (OpenCV, NumPy) only for generating test images and converting results to PNG

## Repository layout
```
src/main.cu                  CUDA program (blur + Sobel kernels, PGM I/O, timing)
scripts/generate_images.py   creates synthetic test images
Makefile                     build and run targets
logs/                        build log, execution log, GPU info
data/output/png/             sample result images
proof_of_execution.zip       logs, sample images, and source
```

## Build and run
```bash
git clone https://github.com/AbdulKadher-S/CUDA-NPP-Image-Capstone.git
cd CUDA-NPP-Image-Capstone
mkdir -p data/input data/output logs

# 1. generate test images: [count] [size] [output_dir]
python3 scripts/generate_images.py 300 1024 data/input

# 2. build
make            # or: nvcc -O2 -o capstone src/main.cu

# 3. run: ./capstone <input_dir> <output_dir>
./capstone data/input data/output
# or: make run
```
Command-line arguments: `argv[1]` is the input directory (default `data/input`) and `argv[2]` is the output directory (default `data/output`). Input files must be binary PGM (P5) images.

## Results (Tesla T4, 300 images of 1024x1024)
| Metric | Value |
|---|---|
| Images processed | 300 (1024x1024, 8-bit grayscale) |
| Total GPU kernel time (blur + Sobel) | 51.850 ms |
| Average per image | about 0.173 ms |
| Typical per-image time | about 0.16 ms |
| Kernel throughput | about 6 gigapixels per second |

Notes on the timings:
- The first image is slower (0.275 ms) because of GPU warm-up.
- One image took 2.121 ms, and a group of about 17 images near the end ran at about 0.23 ms, most likely from GPU clock/power-state changes on the shared Colab T4. These raise the average above the typical 0.16 ms.
- Timings cover the two kernels only (CUDA events). Host-to-device copies, device-to-host copies, and file I/O are not included.

An earlier smaller run (20 images of 512x512) took 1.149 ms in total, about 0.05 ms per image.

Original, blurred and edge output for one image (left to right):

![comparison](data/output/png/comparison.png)

## Proof of execution
- `logs/execution_log.txt`: program output with GPU name and per-image timings
- `logs/gpu_info.txt`: `nvidia-smi` and `nvcc` versions
- `logs/build_log.txt`: compile log
- `data/output/png/`: sample input, blurred and edge images
- `proof_of_execution.zip`: all of the above plus source

The full set of 300 input and output PGM files is not committed because of size. They can be regenerated with the commands above.

## Notes and lessons learned
- NPP's `nppiFilterGaussBorder_8u_C1R` was not available in this CUDA 13.0 environment, so both filters were written as custom kernels. This also made the pipeline independent of NPP versions.
- Setting up the GPU runtime (a CPU-only runtime has no `nvcc`) and checking toolkit versions took a good part of the work.
- Possible improvements: shared-memory tiling to cut global memory reads, a separable Gaussian (two 1D passes), CUDA streams to overlap copies and compute, and a CPU (OpenCV) baseline for comparison.
