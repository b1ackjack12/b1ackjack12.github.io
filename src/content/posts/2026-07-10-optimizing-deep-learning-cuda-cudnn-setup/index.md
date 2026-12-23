---
title: "A Sane CUDA Toolkit and cuDNN Setup, Step by Step"
description: "The CUDA Toolkit and cuDNN install I settled on after too many broken environments: matching versions, where the files go, which variables to export, and how to verify it."
seoTitle: "CUDA Toolkit and cuDNN Setup for PyTorch, Step by Step"
seoDescription: "A CUDA and cuDNN install workflow that survives: version matching, PATH setup, and verification steps that actually catch mistakes."
slug: "optimizing-deep-learning-cuda-cudnn-setup"
date: 2026-07-10
author: "B1ack"
draft: false
noindex: true
keyword: "ML Initial Settings"
thumbnail: "./thumbnail.jpg"
tags: ["deep-learning", "nvidia", "cuda", "cudnn", "gpu-acceleration"]
---

## Introduction

I have set up GPU environments for image processing work more times than I can count, on workstations, lab machines and cloud VMs, and I still treat every fresh CUDA install with suspicion. The failure is always the same shape: everything looks installed, `nvidia-smi` shows a GPU, and then the framework silently falls back to CPU or crashes at the first convolution because one layer of the stack doesn't match the others.

cuDNN is the performance back-end that TensorFlow, PyTorch, MXNet and most other frameworks use under the hood, so getting the CUDA Toolkit and cuDNN right once saves hours later. This post is the workflow I settled on for a fresh Linux workstation or cloud VM: environment variables, directory layout, and the checks that actually catch mistakes.

## What cuDNN adds

cuDNN provides tuned GPU kernels for convolutions, fully connected layers, recurrent networks and so on, behind a thin, uniform API that calls into the CUDA driver and runtime (it targets NVIDIA GPUs only). The framework still does most of the work; cuDNN just has to be somewhere the compiler can find its headers and the linker can find its library. The official cuDNN developer guide spells these requirements out and notes that performance depends on matching the CUDA version and GPU architecture.

## Installing the CUDA Toolkit

1. Pick a supported distribution. The CUDA Linux packages are available for Ubuntu and CentOS.
2. Download the installer from NVIDIA's CUDA Toolkit archive, picking the version that matches your GPU driver. The full runfile works offline; the network installer (the `.deb`/`.rpm` repository packages) gives a smaller install managed by your package manager.
3. Run it:
   ```bash
   sudo sh cuda_<version>_linux.run
   ```  
   Select the CUDA Toolkit and skip the CUDA Driver if the system already has a recent enough driver. (The sample programs are no longer bundled with the installer; they live in NVIDIA's `cuda-samples` repository on GitHub now.)
4. Check the compiler. The toolkit puts `nvcc` in `/usr/local/cuda/bin`.
   ```bash
   nvcc --version
   ```  

By default the runtime library lands in `/usr/local/cuda/lib64` and the headers in `/usr/local/cuda/include`. NVIDIA's documentation shows these paths and explains that `CUDA_HOME` can point at the install directory.

## Installing cuDNN

cuDNN ships as a compressed archive (`cudnn-linux-x86_64-<version>_cuda<major>-archive.tar.xz`). Extract it and copy the headers and libraries into the same `/usr/local/cuda` prefix you used for the toolkit:

```bash
tar -xvf cudnn-linux-x86_64-<version>_cuda<major>-archive.tar.xz
sudo cp cudnn-*-archive/include/cudnn*.h /usr/local/cuda/include
sudo cp -P cudnn-*-archive/lib/libcudnn* /usr/local/cuda/lib64
sudo chmod a+r /usr/local/cuda/include/cudnn*.h /usr/local/cuda/lib64/libcudnn*
```

The archive extracts to a `cudnn-*-archive` folder with `include` and `lib` inside; copying them into `/usr/local/cuda` keeps everything under one prefix. Two details matter. The `-P` flag preserves the symlinks between the versioned library files; leave it out and every `.so` symlink becomes a full duplicate copy. And if you're following an older tutorial that says the archive extracts to a plain `cuda/` folder with a `lib64` directory, that was the old `.tgz` layout used up through cuDNN 8.2, and it no longer matches what NVIDIA ships.

![cuDNN Installation Folder Structure](./figure-1.jpg)

## Environment variables

The compiler and linker need to know where the CUDA and cuDNN headers and libraries are. Two variables do that:

| Variable | Purpose | Typical Value |
|----------|---------|---------------|
| `CUDA_HOME` | Base path to CUDA installation | `/usr/local/cuda` |
| `LD_LIBRARY_PATH` | Runtime lookup path for shared objects | `$CUDA_HOME/lib64` |

Add them to your shell profile (`~/.bashrc` or `~/.zshrc`) and re-source it:

```bash
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

Adding `$CUDA_HOME/bin` to `PATH` makes `nvcc` and friends callable directly.

The checklist I run through:

* `$CUDA_HOME` points at the right toolkit directory.
* `$CUDA_HOME/bin` is prepended to `PATH`.
* `$CUDA_HOME/lib64` is prepended to `LD_LIBRARY_PATH`.
* `nvidia-smi` shows the driver is active and reports the CUDA version.
* `$CUDA_HOME/include/cudnn.h` and `$CUDA_HOME/lib64/libcudnn.so` both exist.

![Environment Variable Configuration Flowchart](./figure-2.jpg)

## Verifying the install

With the paths set, compile a minimal C++ program against cuDNN:

```cpp
#include <cudnn.h>
#include <iostream>

int main() {
    cudnnHandle_t handle;
    cudnnCreate(&handle);
    std::cout << "cuDNN initialized successfully.\n";
    cudnnDestroy(handle);
    return 0;
}
```

Point the compiler at the CUDA include and library paths and run it:

```bash
g++ check_cudnn.cpp -o check_cudnn \
    -I$CUDA_HOME/include -L$CUDA_HOME/lib64 -lcudnn
./check_cudnn
```

If it prints `cuDNN initialized successfully.`, the headers and shared library are wired up. Most of the time, though, I check through the framework instead of raw C++. For PyTorch:

```python
import torch
print(torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("cuDNN enabled:", torch.backends.cudnn.is_available())
print("cuDNN version:", torch.backends.cudnn.version())
```

`torch.cuda.is_available()` returning `True` and a cuDNN version printing means the stack is ready for GPU training.

## Things that have cost me an afternoon

- Version mismatch. cuDNN has to match the CUDA Toolkit major version, and the installed driver has to support both. Check the official support matrix before downloading, not after the framework starts throwing `CUDNN_STATUS_NOT_INITIALIZED`.
- `libcudnn.so` not found at runtime. Almost always `LD_LIBRARY_PATH` wasn't updated in the current shell. Re-source the profile or open a new terminal.
- Several CUDA versions on one machine. `CUDA_HOME`, `PATH` and `LD_LIBRARY_PATH` all have to point at the same one. The sneakiest version is `nvcc --version` reporting one toolkit while the runtime linker loads libraries from another, so check both.
- Framework-bundled CUDA versus system CUDA. Modern PyTorch pip wheels ship their own CUDA runtime libraries, so `torch.cuda.is_available()` can return `True` while the system toolkit is broken. That's fine until the day you compile a custom extension against the system toolkit and find the mismatch.

## Conclusion

A working CUDA and cuDNN setup comes down to three things: matching versions (driver, toolkit, cuDNN), putting the headers and libraries where the compiler and linker look, and exporting `CUDA_HOME`, `PATH` and `LD_LIBRARY_PATH` consistently. Do that once, verify with `nvidia-smi` and a quick framework check, and you can get back to training. When in doubt, NVIDIA's CUDA and cuDNN documentation and their version support matrix are the references I trust.
