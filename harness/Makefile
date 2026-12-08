NVCC ?= nvcc
TARGET := bench_warpqec

$(TARGET): bench_warpqec_blackbox.cu ../include/warpqec_c_api.h
	$(NVCC) -O3 -I../include bench_warpqec_blackbox.cu -o $(TARGET) -lwarpqec

.PHONY: clean
clean:
	rm -f $(TARGET)
