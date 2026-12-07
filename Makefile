NVCC ?= nvcc
ARCH ?= sm_89
HOST_CXX ?= $(shell command -v g++-14 || command -v g++)
CXX ?= $(HOST_CXX)

NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Iinclude -Xcompiler -fPIC
ifneq ($(HOST_CXX),)
NVCCFLAGS += -ccbin $(HOST_CXX)
endif

CUDA_LIB_DIR ?= $(shell dirname $(shell which $(NVCC)))/../lib64
CXXFLAGS := -O3 -std=c++17 -Iinclude -Ibenchmarks -I$(shell dirname $(shell which $(NVCC)))/../include

TARGET := libcuda_cloth.so
BENCH  := bench
SRCS   := src/cuda_cloth.cu
HDRS   := include/cuda_cloth.h include/math_cuda.cuh include/body_bvh_cuda.cuh include/spatial_hash_cuda.cuh

.PHONY: all clean ptxas

all: $(TARGET) $(BENCH)

$(TARGET): $(SRCS) $(HDRS)
	$(NVCC) $(NVCCFLAGS) -shared $(SRCS) -o $(TARGET)

$(BENCH): benchmarks/bench.cpp benchmarks/scenes.hpp include/npz_reader.hpp include/cuda_cloth.h $(TARGET)
	$(CXX) $(CXXFLAGS) benchmarks/bench.cpp -L. -Wl,-rpath,'$$ORIGIN' -lcuda_cloth -L$(CUDA_LIB_DIR) -lcudart -lz -o $(BENCH)

ptxas: $(SRCS) $(HDRS)
	$(NVCC) $(NVCCFLAGS) --ptxas-options=-v -shared $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET) $(BENCH)
