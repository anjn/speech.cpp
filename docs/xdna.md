# Irodori-TTS on AMD XDNA2

Build the experimental Linux x86-64 integration and run the resident Irodori-TTS stream.

The ggml submodule pins the XDNA backend. Build with libdrm development headers and CMake.

    git submodule update --init ggml
    cmake -S . -B build-xdna -DCMAKE_BUILD_TYPE=Release -DGGML_XDNA=ON -DGGML_VULKAN=OFF
    cmake --build build-xdna --target speech irodori-tts-stream irodori-tts-timing

The Irodori v5 MeanFlow NPU path also needs the XDNA2 Irodori workspace with the Python/XRT worker, IRON designs and codec programs. Its launcher starts the executable with the worker pipes. Use the workspace setup and benchmark instructions for the model and runtime dependencies. The resident stream takes one UTF-8 segment per line and writes mono 48 kHz float32 PCM to stdout. An empty input line clears the continuation history. Timing events go to stderr.

The generic ggml backend is separate from the Irodori worker. To build its overlays from source, set GGML_XDNA_BUILD_OVERLAYS and point GGML_XDNA_MLIR_AIE_VENV at a Python environment with mlir_aie and llvm-aie.
