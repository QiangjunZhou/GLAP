NVCC = nvcc
NVCCFLAGS = -arch=sm_86 -std=c++17 --expt-extended-lambda

# Boost settings
BOOST_INC = /usr/include
BOOST_LIB = /usr/lib/x86_64-linux-gnu
BOOST_LINK = -lboost_program_options -lboost_serialization -lboost_iostreams

# OpenMP settings
OPENMP_FLAGS = -Xcompiler -fopenmp

SRC_DIR = benchmark
TEST_DIR = test
HEADERS = $(shell find include -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.cuh' \))
TARGET = benchmark_server
TARGET_PATH = $(TEST_DIR)/$(TARGET)
PROFILE_TARGET = benchmark_server_profile
PROFILE_TARGET_PATH = $(TEST_DIR)/$(PROFILE_TARGET)
PROFILE_FLAGS = -DENABLE_CUDA_PROFILER -lineinfo
INGESTION_TARGET = ingestion_benchmark
INGESTION_TARGET_PATH = $(TEST_DIR)/$(INGESTION_TARGET)
INGESTION_SRC = $(SRC_DIR)/ingestion.cu

all: $(TARGET_PATH)

$(TARGET_PATH): $(SRC_DIR)/main.cu $(HEADERS)
	mkdir -p $(TEST_DIR)
	$(NVCC) $(NVCCFLAGS) -Iinclude -I$(BOOST_INC) -L$(BOOST_LIB) $(BOOST_LINK) $(OPENMP_FLAGS) -O3 -o $@ $<

profile: $(PROFILE_TARGET_PATH)

$(PROFILE_TARGET_PATH): $(SRC_DIR)/main.cu $(HEADERS)
	mkdir -p $(TEST_DIR)
	$(NVCC) $(NVCCFLAGS) $(PROFILE_FLAGS) -Iinclude -I$(BOOST_INC) -L$(BOOST_LIB) $(BOOST_LINK) $(OPENMP_FLAGS) -O3 -o $@ $<

ingestion: $(INGESTION_TARGET_PATH)

$(INGESTION_TARGET_PATH): $(INGESTION_SRC) $(HEADERS)
	mkdir -p $(TEST_DIR)
	$(NVCC) $(NVCCFLAGS) -Iinclude -I$(BOOST_INC) -L$(BOOST_LIB) $(BOOST_LINK) $(OPENMP_FLAGS) -O3 -o $@ $<

clean:
	rm -rf $(TARGET_PATH) $(PROFILE_TARGET_PATH) $(INGESTION_TARGET_PATH)
