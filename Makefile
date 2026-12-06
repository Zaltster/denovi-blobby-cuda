NVCC      ?= nvcc
CUDA_ARCH ?= native
TARGET             := denovi_blobby_cuda
INTERACTIVE_TARGET := denovi_blobby_interactive

NVCC_FLAGS := -O3 -std=c++20 --use_fast_math \
              -Xcompiler -Wall,-Wextra,-Werror \
              -Icuda

ifeq ($(CUDA_ARCH),native)
    NVCC_FLAGS += -arch=native
else
    NVCC_FLAGS += -gencode arch=compute_$(patsubst sm_%,%,$(CUDA_ARCH)),code=$(CUDA_ARCH) \
                  -gencode arch=compute_$(patsubst sm_%,%,$(CUDA_ARCH)),code=compute_$(patsubst sm_%,%,$(CUDA_ARCH))
endif

.PHONY: all interactive run run-interactive clean

all: $(TARGET)

interactive: $(INTERACTIVE_TARGET)

$(TARGET): cuda/main_denovi_demo.cu cuda/blobby_math.cuh cuda/blobby_solver.cuh cuda/blobby_raymarcher.cuh
	$(NVCC) $(NVCC_FLAGS) cuda/main_denovi_demo.cu -o $(TARGET)

$(INTERACTIVE_TARGET): cuda/main_denovi_interactive.cu cuda/blobby_math.cuh cuda/blobby_solver.cuh cuda/blobby_raymarcher.cuh
	$(NVCC) $(NVCC_FLAGS) cuda/main_denovi_interactive.cu -o $(INTERACTIVE_TARGET) -lglut -lGL

run: $(TARGET)
	./$(TARGET) ./out/denovi_blobby_surgery.mp4 ./out/benchmark.json

run-interactive: $(INTERACTIVE_TARGET)
	./$(INTERACTIVE_TARGET)

clean:
	rm -f $(TARGET) $(INTERACTIVE_TARGET)
