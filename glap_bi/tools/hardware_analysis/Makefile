NVCC ?= nvcc
TARGET := bandwidth_benchmark
SOURCE := bandwidth_benchmark.cu

NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_86 -Xcompiler -fopenmp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

clean:
	rm -f $(TARGET)
