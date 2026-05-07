CXX ?= g++
MPICXX ?= mpicxx
NVCC ?= nvcc

BUILD_DIR ?= build
COMMON_OBJ := $(BUILD_DIR)/common.o

CPPFLAGS ?= -Iinclude
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic
SIMD_FLAGS ?= -march=native -fopenmp-simd
OPENMP_FLAGS ?= -march=native -fopenmp
NVCCFLAGS ?= -O3 -std=c++17

.PHONY: all clean mpi cuda package

all: scaler scaler_serial scaler_simd scaler_omp

scaler: scaler_omp
	cp scaler_omp scaler

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(COMMON_OBJ): src/common.cpp include/scaler_common.hpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c src/common.cpp -o $@

scaler_serial: src/scaler_serial.cpp $(COMMON_OBJ)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/scaler_serial.cpp $(COMMON_OBJ) -o $@

scaler_simd: src/scaler_simd.cpp $(COMMON_OBJ)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SIMD_FLAGS) src/scaler_simd.cpp $(COMMON_OBJ) -o $@

scaler_omp: src/scaler_omp.cpp $(COMMON_OBJ)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OPENMP_FLAGS) src/scaler_omp.cpp $(COMMON_OBJ) -o $@

mpi: scaler_mpi

scaler_mpi: src/scaler_mpi.cpp src/common.cpp include/scaler_common.hpp
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) src/scaler_mpi.cpp src/common.cpp -o $@

cuda: scaler_cuda

scaler_cuda: src/scaler_cuda.cu src/common.cpp include/scaler_common.hpp
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) src/scaler_cuda.cu src/common.cpp -o $@

package:
	python3 scripts/build_package.py

clean:
	rm -rf $(BUILD_DIR) \
		scaler scaler.exe \
		scaler_serial scaler_serial.exe \
		scaler_simd scaler_simd.exe \
		scaler_omp scaler_omp.exe \
		scaler_mpi scaler_mpi.exe \
		scaler_cuda scaler_cuda.exe \
		deliverables/*.zip
