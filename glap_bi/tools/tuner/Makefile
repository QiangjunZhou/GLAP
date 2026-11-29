NVCC = nvcc
NVCCFLAGS = -arch=sm_86 -std=c++17 --expt-extended-lambda

# Boost settings
BOOST_INC = /usr/include
BOOST_LIB = /usr/lib/x86_64-linux-gnu
BOOST_LINK = -lboost_program_options -lboost_serialization

# OpenMP settings
OPENMP_FLAGS = -Xcompiler -fopenmp

SRC_DIR = .
TEST_DIR = test

all: parallel_tuner

parallel_tuner: $(SRC_DIR)/parallel_tuner.cu
	mkdir -p $(TEST_DIR)
	$(NVCC) $(NVCCFLAGS) -I$(BOOST_INC) -L$(BOOST_LIB) $(BOOST_LINK) $(OPENMP_FLAGS) -O3 -o $(TEST_DIR)/$@ $<

test: parallel_tuner
	$(TEST_DIR)/parallel_tuner
# ./test/parallel_tuner -h

clean:
	rm -rf $(TEST_DIR)/parallel_tuner